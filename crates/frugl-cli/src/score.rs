//! `frugl score`: asks a trained model questions with known answers and
//! counts how many it gets right, next to the model before training, to
//! always giving the most common answer and to counting words.

pub mod choices;
mod machine;
mod near;
mod page;
mod report;
mod sure;
pub mod table;
pub mod versions;
mod words;

use crate::datafile::{one_line, shared_system};
use crate::folder::{self, Columns};
use crate::help::unknown_option;
use crate::job::{spelling, whole};
use crate::options::{Backend, Common, check_output, check_writable, parse_image_tokens};
use crate::predict::{Texts, field_names};
use crate::program::program_dir;
use crate::right::{
    are_labels, calls_text, fields, label_tokens, meaning, question, reply_tokens,
    reply_with_calls, same_answer, shown,
};
use crate::sample::{SAMPLE_ROWS, open_params, reply_rows, reply_to_pictures, with_logits};
use crate::train::{chat_command, saved_command};
use crate::{file_error, shell_arg};
use frugl_front::{Eval, Module};
use frugl_train::json::Json;
use frugl_train::names::{TOKENIZER, model_file};
use frugl_train::{
    Chats, Conversation, End, Message, Params, Picture, Placed, Role, RunOptions, Sampled, Source,
    Stop, TokenSampling, Told, Trainer, Weights, last_learned, question_and_answer,
};
use page::{Facts, Measured, Page};
use report::{Report, Row};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The most batches of held-out text whose loss is taken.
const BATCHES: usize = 100;

/// The part of the loss of the letter pairs that a model has to save to be
/// better than them.
const BETTER: f64 = 0.02;

/// A question of a file with its right answer.
struct Pair {
    line: usize,
    question: String,
    right: String,
    /// Whether the right answer is a tool call, compared by name and arguments.
    calls: bool,
}

/// The files of the program that the score reads.
struct Files<'a> {
    program: &'a str,
    train: PathBuf,
    /// The questions, or `None` if the program keeps none back.
    test: Option<PathBuf>,
}

impl<'a> Files<'a> {
    /// Those of the program at `program` with `data` in place of its first
    /// file and the questions of `test`, or else those that it keeps back.
    fn new(
        program: &'a str,
        train: &frugl_front::Train,
        data: Option<&Path>,
        test: Option<&Path>,
    ) -> Files<'a> {
        let dir = program_dir(program);
        let val = kept_back(train);
        let val = (train.data.get(val)).map(|d| frugl_train::data_path(dir, data, val, &d.1));
        Files {
            program,
            train: frugl_train::data_path(dir, data, 0, &train.data[0].1),
            test: test.map(Path::to_path_buf).or(val),
        }
    }

    /// Where the questions are: in the training file if there are no others.
    fn asked(&self) -> &Path {
        self.test.as_deref().unwrap_or(&self.train)
    }
}

/// What the options of `frugl score` ask for besides those of [`Common`].
struct Options<'a> {
    load: &'a Path,
    out: Option<&'a Path>,
    page: Option<&'a Path>,
    /// The answers of another tool.
    other: Option<&'a Path>,
    untrained: bool,
    /// How many of 100 answers that it gives alone may be wrong, if the
    /// report says how many those are.
    wrong: Option<f64>,
    /// New texts to sort with it.
    new: Option<&'a Texts>,
    /// The folder of the last version, to ask that one too.
    last: Option<&'a Path>,
    /// The file of `--test`.
    test: Option<&'a Path>,
}

/// Which data source of `train` has the questions: `val`, or the one that
/// `eval` tests on, or the second one.
fn kept_back(train: &frugl_front::Train) -> usize {
    let named = |name: &str| train.data.iter().position(|d| d.0 == name);
    named("val")
        .or(train.eval.as_ref().and_then(|e| named(&e.on)))
        .unwrap_or(1)
}

/// Whether [`command`] can score the model of a run that `t` trained.
pub fn can_score(t: &Trainer, m: &Module) -> bool {
    let test = m.train.as_ref().map(kept_back);
    let test = test.and_then(|i| t.sources.get(i)).map(|s| &s.1);
    match (&t.sources[0].1, test) {
        (Source::Lines(_), _) => true,
        (Source::Chats(train), _) if train.paired => false,
        (Source::Chats(train), test) => {
            let Some(Source::Chats(asked)) = test.or(Some(&t.sources[0].1)) else {
                return false;
            };
            !train.conversations.is_empty()
                && pairs_of(&asked.conversations, Path::new(&asked.file)).is_ok()
        }
        (Source::Tokens(_), Some(Source::Tokens(text))) => {
            t.vocab.is_some() && text.len() > t.shape[1] + 1
        }
        _ => false,
    }
}

/// The error `e` about the questions of `files` with what to do if they are new
/// texts, which want answers and no score.
fn no_answers(e: String, files: &Files, load: &Path, o: &Common) -> String {
    format!(
        "{e}\nIf the file has new texts without answers let the model give them:\n  {} {} -o \
         answers.csv",
        saved_command("predict", files.program, load, o),
        shell_arg(&files.asked().display().to_string())
    )
}

/// Fails for a program whose files hold no right answers.
fn has_answers(train: &frugl_front::Train, files: &Files) -> Result<(), String> {
    if train.grpo.is_some() {
        return Err(
            "a program with `reward` has no right answers to count. Its reward is its score: \
             look at `val reward` in what `frugl train` prints"
                .into(),
        );
    }
    if !train.columns.is_empty() {
        return Err(
            "a program that reads `columns` writes no answers to count. Its score is the `val` \
             that `frugl train` prints with an `eval` clause"
                .into(),
        );
    }
    if files.train.extension().is_some_and(|e| e == "jsonl")
        && frugl_train::read_conversations(&files.train).is_ok_and(|(_, pairs)| pairs)
    {
        return Err(format!(
            "{} holds preference pairs and no questions with right answers. Look at `val` in \
             what `frugl train` prints: step 0 is the model before training",
            files.train.display()
        ));
    }
    Ok(())
}

/// The value of `--wrong`.
fn of_100(v: Option<&String>) -> Result<f64, String> {
    let v = v.ok_or("--wrong needs a number, such as 5 for 5 of 100 answers")?;
    match v.parse() {
        Ok(n) if n > 0.0 && n < 100.0 => Ok(n),
        _ => Err(format!(
            "bad --wrong `{v}`: write how many of 100 answers may be wrong, such as 5"
        )),
    }
}

pub fn command(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = 0.0;
    let (mut test, mut out, mut untrained, mut wrong) = (None, None, true, None);
    let (mut sort, mut text, mut last) = (None, None, None);
    let (mut page, mut other) = (None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--test" => test = Some(Path::new(rest.next().ok_or("--test needs a file")?)),
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--page" => page = Some(Path::new(rest.next().ok_or("--page needs a file")?)),
            "--other" => other = Some(Path::new(rest.next().ok_or("--other needs a file")?)),
            "--no-untrained" => untrained = false,
            "--wrong" => wrong = Some(of_100(rest.next())?),
            "--last" => {
                let dir = rest
                    .next()
                    .ok_or("--last needs the folder of the last version")?;
                last = Some(Path::new(dir).components().as_path());
            }
            "--sort" => sort = Some(rest.next().ok_or("--sort needs a file of new texts")?),
            "--text" => text = Some(rest.next().ok_or("--text needs the name of a column")?),
            "--image-tokens" => o.image_tokens = parse_image_tokens(rest.next())?,
            // The answers are the most likely ones to the questions.
            "--temperature" | "--prompt" => return Err(unknown_option("score", a)),
            _ if o.parse(a, &mut rest)? => {}
            _ => return Err(unknown_option("score", a)),
        }
    }
    let load = o.loaded("score")?;
    let train = m.train.as_ref().ok_or("the program has no train block")?;
    let files = Files::new(path, train, o.data, test);
    has_answers(train, &files)?;
    if last.is_some() && wrong.is_some() {
        return Err(
            "--last compares two versions and --wrong is about one. Run them one after the other"
                .into(),
        );
    }
    let old = last.map_or(Vec::new(), |dir| files_of(dir).to_vec());
    if let Some(gone) = old.iter().find(|f| !f.is_file()) {
        return Err(format!(
            "--last needs the folder of the last version with its trained model, and {} is not \
             there",
            gone.display()
        ));
    }
    let new = match (sort, wrong, out) {
        (None, ..) if text.is_some() => {
            return Err("--text names the column of the texts that --sort FILE has".into());
        }
        (None, ..) => None,
        (Some(_), None, _) => {
            return Err(
                "--sort needs --wrong with how many of 100 answers may be wrong, such as --wrong 5"
                    .into(),
            );
        }
        (Some(_), _, None) => {
            return Err("--sort needs -o with the .csv file to write".into());
        }
        (Some(sort), ..) => Some(Texts::open(
            sort,
            text.map(String::as_str),
            Columns::beside(path).as_ref(),
            &table::ADDED,
        )?),
    };
    let texts = sort.map_or(Vec::new(), |dir| crate::predict::files_in(Path::new(dir)));
    for (option, out) in [("-o", out), ("--page", page)] {
        if let Some(out) = out {
            let mut read = vec![load, files.asked()];
            read.extend(other);
            read.extend(sort.map(Path::new));
            read.extend(texts.iter().map(PathBuf::as_path));
            read.extend(old.iter().map(PathBuf::as_path));
            check_output(option, out, (path, m), &o, &read)?;
            if last.is_some_and(|dir| is_in(out, dir)) {
                return Err(format!(
                    "{option} {} is in the folder of the last version. --last writes compared.txt \
                     there and leaves the other files. Name a file in another place",
                    out.display()
                ));
            }
            check_writable(out)?;
        }
    }
    if let (Some(out), Some(page)) = (out, page)
        && (place(out) == place(page) || frugl_train::same_file(out, page))
    {
        return Err("-o and --page name the same file, so give each its own".into());
    }
    if page.is_some() && sort.is_some() {
        return Err(
            "--sort writes a table of new texts and --page shows the test, so run them one after \
             the other"
                .into(),
        );
    }
    if page.is_some() && files.test.is_none() {
        return Err(format!(
            "--page needs questions that the model did not learn from and {path} keeps none back. \
             Give them with --test FILE"
        ));
    }
    let opts = Options {
        load,
        out,
        page,
        other,
        untrained,
        wrong,
        new: new.as_ref(),
        last,
        test,
    };
    if let (Some(_), None, Some(asked)) = (o.data, test, &files.test) {
        eprintln!(
            "note: --data is the training file, so this still asks the questions of {}. --test \
             FILE asks others",
            asked.display()
        );
    }
    let ext = |p: &Path| p.extension().and_then(|e| e.to_str()).map(str::to_string);
    let kind = ext(&files.train);
    let wants = match kind.as_deref() {
        Some("jsonl") => {
            "a .jsonl file with a conversation on each line that ends with its answer or a table (CSV or Excel) with a question and its answer in each row"
        }
        Some("txt") => "a .txt file like the one that the model learned from",
        _ => {
            return Err(format!(
                "{} holds tokens and no questions with right answers. Look at `val` in what \
                 `frugl train` prints: step 0 is the model before training and a lower number \
                 is better",
                files.train.display()
            ));
        }
    };
    let table = kind.as_deref() == Some("jsonl") && is_table(files.asked());
    if ext(files.asked()) != kind && !table {
        let e = format!(
            "{}: this program is tested with {wants}",
            files.asked().display()
        );
        return Err(match kind.as_deref() {
            Some("jsonl") => no_answers(e, &files, load, &o),
            _ => e,
        });
    }
    if kind.as_deref() == Some("jsonl") {
        // These come with the program, unless an option names another file.
        let train = o.data.is_none().then_some(&files.train);
        let own = train
            .into_iter()
            .chain(files.test.iter().filter(|_| test.is_none()));
        if let Some(f) = own
            .into_iter()
            .find(|f| f.try_exists().is_ok_and(|there| !there))
        {
            return Err(format!(
                "{}: No such file or directory. {path} learns from it or is tested with it, so \
                 copy the whole folder of the program",
                f.display()
            ));
        }
    }
    o.pick_backend(false);
    if kind.as_deref() == Some("jsonl") {
        return score_chats(o, src, m, &files, &opts);
    }
    if last.is_some() {
        return Err(format!(
            "--last compares two folders of `frugl new DATA --job` and {path} learned from {}",
            files.train.display()
        ));
    }
    if wrong.is_some() {
        return Err(format!(
            "--wrong needs a model that sorts texts into labels, and {path} learned from {}. \
             `frugl new FILE.csv --job labels -o FOLDER` writes a program for that",
            files.train.display()
        ));
    }
    let t = o.trainer(path, src, m, false)?;
    // Text without questions gets a loss.
    match (t.answers(0.0, o.seed, 1, o.device()), &t.sources[0].1) {
        (Err(_), Source::Tokens(_)) => score_text(&o, src, m, &files, &opts),
        (Err(e), _) => Err(e),
        (Ok(_), _) => score_lines(&o, src, m, &t, &files, &opts),
    }
}

/// Whether the file `path`, or the one that it links to, is in the folder
/// `dir`. It may not be there yet.
fn is_in(path: &Path, dir: &Path) -> bool {
    let place = match path.canonicalize() {
        Ok(real) => real.parent().map(Path::to_path_buf),
        Err(_) => crate::dir_of(path).canonicalize().ok(),
    };
    place.is_some() && place == dir.canonicalize().ok()
}

/// `question` without what does not make it another one: capitals and
/// how many spaces it has where.
pub fn same_question(question: &str) -> String {
    one_line(&question.to_lowercase())
}

/// What `messages` ask before the last reply that a model learns, without the
/// system message. By this a question is the same one in the files of two
/// versions.
pub fn asks(messages: &[Message]) -> String {
    same_question(&question(last_learned(messages).map_or(messages, |l| l.1)))
}

/// The question and the right answer of each of the conversations `chats`
/// of the file `path`. The answer is the last one that the model learns, so
/// never one of weight 0.
fn pairs_of(chats: &[Conversation], path: &Path) -> Result<Vec<Pair>, String> {
    (chats.iter())
        .map(|c| {
            let at = |e: &str| format!("{}:{}: {e}", path.display(), c.line);
            let ends = c.messages.last().map(|m| m.role) == Some(Role::Assistant);
            let (right, asked) = match last_learned(&c.messages) {
                Some(found) if ends => found,
                _ => {
                    return Err(at(
                        "the last message is not the right answer of an assistant",
                    ));
                }
            };
            let calls = !right.tool_calls.is_empty();
            if right.content.trim().is_empty() && !calls {
                return Err(at("the right answer is empty"));
            }
            Ok(Pair {
                line: c.line,
                question: question(asked),
                right: match calls {
                    true => calls_text(&right.tool_calls),
                    false => right.content.clone(),
                },
                calls,
            })
        })
        .collect()
}

/// Where the file `path` is or will be.
fn place(path: &Path) -> Option<PathBuf> {
    let dir = crate::dir_of(path).canonicalize().ok()?;
    Some(dir.join(path.file_name()?))
}

/// Fails if a page is asked for and all of `pairs` are questions of the
/// training file, before the model takes its time.
fn has_new(pairs: &[Pair], train: &[Pair], files: &Files, opts: &Options) -> Result<(), String> {
    let known: HashSet<String> = train.iter().map(|p| same_question(&p.question)).collect();
    let new = |p: &Pair| !known.contains(&same_question(&p.question));
    match opts.page.is_none() || pairs.iter().any(new) {
        true => Ok(()),
        false => Err(format!(
            "every question of {} is also in {}, so a page would show no test. Give questions \
             that are not in that file with --test FILE",
            files.asked().display(),
            files.train.display()
        )),
    }
}

/// The answers of the other tool, `theirs` of the file `path`, to `pairs`, the
/// questions of the file `asked`.
fn answers_to(
    pairs: &[Pair],
    theirs: Vec<Pair>,
    path: &Path,
    asked: &Path,
) -> Result<Vec<String>, String> {
    let mut answers: HashMap<String, Pair> = HashMap::new();
    for p in theirs {
        let question = same_question(&p.question);
        match answers.get(&question) {
            Some(q) if !same_answer(&q.right, &p.right, q.calls || p.calls) => {
                return Err(format!(
                    "{}: lines {} and {} have two answers to the same question. Leave one of them \
                     out",
                    path.display(),
                    q.line,
                    p.line
                ));
            }
            Some(_) => {}
            None => {
                answers.insert(question, p);
            }
        }
    }
    (pairs.iter())
        .map(|p| {
            answers
                .get(&same_question(&p.question))
                .map(|q| q.right.clone())
                .ok_or_else(|| {
                    format!(
                        "{} has no answer to the question on line {} of {}: {:?}. Add it with the \
                     answer of the other tool, or with the answer `none` if it gave none",
                        path.display(),
                        p.line,
                        asked.display(),
                        one_line(&p.question).chars().take(60).collect::<String>()
                    )
                })
        })
        .collect()
}

/// Whether `path` is a table with a question and its answer in each row.
fn is_table(path: &Path) -> bool {
    let tables = ["csv", "xlsx", "xlsm"];
    (path.extension()).is_some_and(|e| tables.iter().any(|t| e.eq_ignore_ascii_case(t)))
}

/// The questions and answers on the lines of the file `path`.
fn read_lines(path: &Path, separator: &str) -> Result<Vec<Pair>, String> {
    let text = frugl_train::read_text(path).map_err(|e| file_error(path, &e))?;
    let pairs: Vec<Pair> = (text.lines().enumerate())
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| {
            let (question, right) = question_and_answer(line, separator)
                .map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
            Ok(Pair {
                line: i + 1,
                question: question.into(),
                right: right.into(),
                calls: false,
            })
        })
        .collect::<Result<_, String>>()?;
    match pairs.is_empty() {
        true => Err(format!(
            "{}: no lines with a question and its answer",
            path.display()
        )),
        false => Ok(pairs),
    }
}

/// The params of the model before training: those that the program starts
/// from, or none, so that all are drawn as at the start of the training.
fn start_params(t: &Trainer, m: &Module, files: &Files) -> Result<Params, String> {
    match m.train.as_ref().and_then(|t| t.checkpoint.as_ref()) {
        Some(file) => (t.open_from(&program_dir(files.program).join(file)))
            .map_err(|e| format!("{e}. --no-untrained scores without the model before training")),
        None => Ok(Vec::new().into()),
    }
}

/// Says on stderr how far the questions are, about four times.
struct Progress {
    what: &'static str,
    done: usize,
    of: usize,
}

impl Progress {
    fn new(what: &'static str, of: usize) -> Progress {
        eprintln!("asking {what} {of} questions");
        Progress { what, done: 0, of }
    }

    fn add(&mut self, n: usize) {
        let quarters = |done: usize| done * 4 / self.of.max(1);
        let before = quarters(self.done);
        self.done += n;
        if quarters(self.done) > before {
            let (what, done, of) = (self.what, self.done, self.of);
            eprintln!("asked {what} {done} of {of} questions");
        }
    }
}

const TRAINED: &str = "the trained model";
const BEFORE: &str = "the model before training";
const LAST: &str = "the last version";

/// Asks the trained model with `ask`, and the one before training unless
/// `opts` says not to.
fn ask_both(
    t: &Trainer,
    m: &Module,
    files: &Files,
    opts: &Options,
    ask: impl Fn(Params, &'static str) -> Result<Replies, String>,
) -> Result<Both, String> {
    // One model is in memory at a time.
    let given = ask(open_params(t, opts.load)?, TRAINED)?;
    let memory = machine::peak_memory();
    let start = match opts.untrained {
        true => Some(start_params(t, m, files)?),
        false => None,
    };
    // A file of weights may lack a state that the logits read.
    let start = start.filter(|start| {
        let whole = t.check_states(start).is_ok();
        if !whole {
            eprintln!("note: {BEFORE} is not asked, as it has no value for a state that it reads");
        }
        whole
    });
    let untrained = match start {
        Some(start) => Some(ask(start, BEFORE)?.texts),
        None => None,
    };
    Ok(Both {
        given,
        memory,
        untrained,
    })
}

/// The answers of a model.
struct Replies {
    texts: Vec<String>,
    /// How sure the model is of each, from 0 to 1, if it was asked for that.
    sure: Vec<f64>,
    /// How long they took and how many the model wrote at once.
    time: Duration,
    at_once: usize,
}

/// The answers of the trained model, the most memory that this computer had
/// taken by then and the answers of the model before training.
struct Both {
    given: Replies,
    memory: Option<u64>,
    untrained: Option<Vec<String>>,
}

/// The `reply` of a model as the report gives it, next to the `right`
/// answer. The right answer may fill the context to its last token. The
/// model then has no room to end it, so it is not shown as cut off.
fn given(reply: &str, end: End, right: &str, calls: bool) -> String {
    let whole = match end {
        End::Stop => true,
        End::Context => same_answer(reply, right, calls),
        End::Length => false,
    };
    shown(reply, !whole)
}

/// The questions of a file of conversations as a model reads them.
struct Questions {
    chats: Vec<Conversation>,
    pairs: Vec<Pair>,
    /// Whether each fits in the context, so that it is asked.
    asked: Vec<bool>,
    skipped: Vec<(usize, String)>,
    /// The most tokens that one that is skipped needs, or 0.
    most: usize,
    /// Those that are asked.
    prompts: Vec<TokenSampling>,
    /// The pictures of each of these, or none if no question has one.
    pictures: Vec<Vec<Placed>>,
    /// The chat template, to read tool calls from a reply.
    template: Told,
}

impl Questions {
    /// Those of `chats`, the conversations of the file `path`, for the model
    /// of `t` with the chat template `template`. `see` reads a picture file.
    /// With `sure` the model says how likely each answer is.
    fn new(
        t: &Trainer,
        mut see: impl FnMut(&Path) -> Result<(Arc<Picture>, bool), String>,
        template: &Told,
        path: &Path,
        chats: Vec<Conversation>,
        sure: bool,
    ) -> Result<Questions, String> {
        let tk = t.tokenizer().ok_or("the model has no tokenizer")?;
        let pairs = pairs_of(&chats, path)?;
        let context = t.shape[1];
        let stops = template.stops(tk)?;
        let (mut prompts, mut pictures, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
        let (mut longest, mut most) = (0, 0);
        let encoder = tk.encoder();
        let dir = path.parent().unwrap_or(Path::new(""));
        for (c, pair) in chats.iter().zip(&pairs) {
            let at = |e: String| format!("{}:{}: {e}", path.display(), c.line);
            let (_, messages) = last_learned(&c.messages).ok_or_else(|| at("no answer".into()))?;
            let (prompt, _) = template.tokens(tk, messages, &c.tools, true).map_err(at)?;
            let files = messages.iter().flat_map(|m| &m.pictures);
            let seen: Result<Vec<_>, _> = files.map(|(_, f)| Ok(see(&dir.join(f))?.0)).collect();
            let seen = seen.map_err(at)?;
            let (prompt, placed) = template.place(tk, prompt, &seen).map_err(at)?;
            let answer = match pair.calls {
                true => {
                    let end = messages.len() + 1;
                    let (full, _) = template
                        .tokens(tk, &c.messages[..end], &c.tools, false)
                        .map_err(at)?;
                    full.len().saturating_sub(prompt.len())
                }
                false => encoder
                    .encode(pair.right.trim())
                    .map_err(|c| at(format!("the tokenizer has no token for {c:?}")))?
                    .len(),
            };
            let needs = prompt.len() + answer;
            if needs > context {
                most = most.max(needs);
                skipped.push((
                    pair.line,
                    format!(
                        "the question and its answer have {needs} tokens and the model reads \
                         {context}"
                    ),
                ));
                prompts.push(None);
                continue;
            }
            longest = longest.max(answer);
            prompts.push(Some(prompt));
            pictures.push(placed);
        }
        let rights: Vec<&str> = pairs.iter().map(|p| p.right.as_str()).collect();
        let tokens = match report::labels(&[], &rights) {
            true => label_tokens(longest),
            false => reply_tokens(longest),
        };
        if pictures.iter().all(Vec::is_empty) {
            pictures.clear();
        }
        Ok(Questions {
            pictures,
            asked: prompts.iter().map(Option::is_some).collect(),
            prompts: (prompts.into_iter().flatten())
                .map(|prompt| TokenSampling {
                    prompt,
                    tokens,
                    temperature: 0.0,
                    seed: 0,
                    stops: stops.clone(),
                    logprob: sure,
                })
                .collect(),
            chats,
            pairs,
            skipped,
            most,
            template: template.clone(),
        })
    }

    /// The right answers to those that are asked.
    fn rights(&self) -> Vec<&str> {
        let pairs = self.pairs.iter().zip(&self.asked);
        pairs
            .filter(|(_, asked)| **asked)
            .map(|(p, _)| &*p.right)
            .collect()
    }

    /// The answers of the model with `params`, stored as `weights`. `what`
    /// it is goes into the progress. It answers only the first `most`
    /// questions, and fewer if the next ones would go on after `until`. With
    /// `logprob` it gives how likely each answer was, as all its tokens.
    fn ask(
        &self,
        o: &Common,
        t: &Trainer,
        params: Params,
        weights: Weights,
        what: &'static str,
        (most, until): (usize, Option<Instant>),
    ) -> Result<Replies, String> {
        let all = &self.prompts[..most.min(self.prompts.len())];
        let mut replies = Vec::with_capacity(all.len());
        let mut sure = Vec::with_capacity(all.len());
        if all.is_empty() {
            return Ok(Replies {
                texts: replies,
                sure,
                time: Duration::ZERO,
                at_once: 1,
            });
        }
        let tk = t.tokenizer().ok_or("the model has no tokenizer")?;
        let rights = self.rights();
        let asked: Vec<(&Conversation, &Pair)> = (self.chats.iter().zip(&self.pairs))
            .zip(&self.asked)
            .filter(|(_, asked)| **asked)
            .map(|((c, p), _)| (c, p))
            .collect();
        let mut progress = Progress::new(what, all.len());
        let rows = all.len().min(SAMPLE_ROWS);
        let (mut last, mut late) = (Instant::now(), false);
        let each = |group: Vec<Sampled>| {
            progress.add(group.len());
            for r in group {
                let i = replies.len();
                let prompt = &all[i].prompt;
                let mut text = tk.decode_after(prompt, &r.tokens);
                let calls = match asked.get(i) {
                    Some((chat, pair)) if pair.calls => {
                        let reply = self.template.read_reply(&text, &chat.tools);
                        let made = reply.map(|r| r.tool_calls).unwrap_or_default();
                        text = reply_with_calls(text, &made);
                        true
                    }
                    _ => false,
                };
                let end = match r.stop {
                    Stop::Token(_) => End::Stop,
                    Stop::Length if prompt.len() + r.tokens.len() == t.shape[1] => End::Context,
                    Stop::Length => End::Length,
                };
                let right = rights.get(i).copied().unwrap_or("");
                replies.push(given(&text, end, right, calls));
                if all[0].logprob {
                    // Nothing is no answer to be sure of.
                    sure.push(match r.tokens.is_empty() {
                        true => 0.0,
                        false => r.logprob.exp(),
                    });
                }
            }
            let now = Instant::now();
            late = until.is_some_and(|t| now + (now - last) > t);
            last = now;
            match late {
                true => Err("out of time".into()),
                false => Ok(()),
            }
        };
        let asked = match self.pictures.is_empty() {
            true => reply_rows(o, t, params, weights, rows, all, each),
            false => reply_to_pictures(o, t, params, weights, all.iter().zip(&self.pictures), each),
        };
        // A time that is up needs no measure of it.
        let time = match late {
            true => Duration::ZERO,
            false => asked?,
        };
        Ok(Replies {
            texts: replies,
            sure,
            time,
            at_once: match t.in_turn() || !self.pictures.is_empty() {
                true => 1,
                false => rows,
            },
        })
    }
}

/// The labels that a model picks from.
struct Labels {
    names: Vec<String>,
    /// The tokens of each with the one that ends a reply, so that a label that
    /// another one starts with does not win for being short.
    tokens: Vec<Vec<u32>>,
}

impl Labels {
    /// The right answers of `train`. Fails if they or those of `asked` are no
    /// labels, or if the model learned the questions that it is asked.
    fn new(
        train: &[Pair],
        asked: &[Pair],
        files: &Files,
        tk: &frugl_train::Tokenizer,
        template: &Told,
    ) -> Result<Labels, String> {
        let file = files.train.display();
        if files.test.is_none() {
            return Err(format!(
                "--wrong needs questions that the model did not learn, and the program keeps none \
                 of {file} back. Give others with --test FILE"
            ));
        }
        let (learned, right) = (rights(train), rights(asked));
        if !report::labels(&learned, &right) {
            return Err(format!(
                "--wrong needs a model that sorts texts into labels, and the answers of {file} are \
                 not a few short ones that come again. Score it without --wrong"
            ));
        }
        let names = spelled(&learned);
        let end = template.stops(tk)?.pop();
        let tokens = (names.iter())
            .map(|l| {
                let mut tokens = (tk.encoder().encode(l))
                    .map_err(|c| format!("the tokenizer has no token for {c:?}"))?;
                tokens.extend(end);
                Ok(tokens)
            })
            .collect::<Result<_, String>>()?;
        Ok(Labels { names, tokens })
    }

    /// The likeliest label after each of `prompts` and its share of the
    /// probability of all labels. No label and 0 for a prompt without tokens or
    /// one that leaves no room for a label.
    fn pick(
        &self,
        o: &Common,
        t: &Trainer,
        params: Params,
        weights: Weights,
        what: &'static str,
        prompts: &[Vec<u32>],
    ) -> Result<Replies, String> {
        let longest = self.tokens.iter().map(Vec::len).max().unwrap_or(0);
        let fits = |p: &[u32]| !p.is_empty() && p.len() + longest <= t.shape[1] + 1;
        let asked: Vec<_> = (prompts.iter().filter(|p| fits(p)))
            .map(|p| (p.to_vec(), self.tokens.clone()))
            .collect();
        let sums = choices::sums(o, t, params, weights, what, &asked)?;
        let mut sums = sums.into_iter();
        let pick = |p: &Vec<u32>| match fits(p).then(|| sums.next()).flatten().flatten() {
            Some(sums) => {
                let (at, share) = likeliest(&sums);
                (self.names[at].clone(), share)
            }
            None => (String::new(), 0.0),
        };
        let (texts, sure) = prompts.iter().map(pick).unzip();
        Ok(Replies {
            texts,
            sure,
            time: Duration::ZERO,
            at_once: 1,
        })
    }
}

/// Each label of `learned` once, in order. One that is written in several ways,
/// such as with a capital, is written as most of them are.
fn spelled(learned: &[&str]) -> Vec<String> {
    let mut times: HashMap<&str, usize> = HashMap::new();
    for l in learned {
        *times.entry(l.trim()).or_default() += 1;
    }
    let mut names: Vec<(&str, usize)> = times.into_iter().collect();
    names.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let mut seen = HashSet::new();
    names.retain(|(l, _)| seen.insert(meaning(l)));
    let mut names: Vec<String> = names.into_iter().map(|(l, _)| l.to_string()).collect();
    names.sort();
    names
}

/// The fewest texts whose same start or end is no chance.
const ALIKE: usize = 20;

/// The words that all of `texts` start with, or nothing. The text may go on in
/// the middle of a word, so they end with a space or another sign.
fn same_start(texts: &[String]) -> &str {
    let Some(first) = texts.first().filter(|_| texts.len() >= ALIKE) else {
        return "";
    };
    let same = |t: &String| -> usize {
        let both = first.chars().zip(t.chars()).take_while(|(a, b)| a == b);
        both.map(|(a, _)| a.len_utf8()).sum()
    };
    let start = &first[..texts.iter().map(same).min().unwrap_or(0)];
    let start = start.trim_end_matches(char::is_alphanumeric);
    match start.contains(char::is_alphanumeric) {
        true => start,
        false => "",
    }
}

/// Fails if all `learned` texts have the same words before or after them, such
/// as a question about the text, and one of the texts `new` does not.
fn same_words(learned: &[Pair], asked: &[Pair], new: &Texts) -> Result<(), String> {
    let backwards = |s: &str| s.chars().rev().collect::<String>();
    let all = || learned.iter().chain(asked).map(|p| p.question.trim());
    let (starts, ends): (Vec<_>, Vec<_>) = all().map(|q| (q.to_string(), backwards(q))).unzip();
    let (start, end) = (same_start(&starts), backwards(same_start(&ends)));
    for (line, _, text) in new.rows.iter().filter(|r| !r.2.is_empty()) {
        let (words, has, put) = match (text.starts_with(start), text.ends_with(&end)) {
            (false, _) => (start, "starts", "before"),
            (_, false) => (&end[..], "ends", "after"),
            _ => continue,
        };
        return Err(format!(
            "every text that the model learned {has} with {words:?} and the new text on line {line} \
             of --sort does not, so its answers would be worse than the promise. Put these words \
             {put} each new text"
        ));
    }
    Ok(())
}

/// The tokens that the model reads before it answers the new `text`. None for
/// an empty text or one with a character that the model does not know, which a
/// person has to look at.
fn new_prompt(
    tk: &frugl_train::Tokenizer,
    template: &Told,
    system: Option<&str>,
    text: &str,
) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let system = system.map(|s| Message::new(Role::System, s));
    let messages: Vec<Message> = (system.into_iter())
        .chain([Message::new(Role::User, text)])
        .collect();
    let read = template.tokens(tk, &messages, &[], true);
    read.map(|(tokens, _)| tokens).unwrap_or_default()
}

/// The index of the highest of the log probabilities `sums` and its share of
/// the probability of all.
fn likeliest(sums: &[f64]) -> (usize, f64) {
    let at = choices::best(sums.iter().copied());
    let all: f64 = sums.iter().map(|s| (s - sums[at]).exp()).sum();
    (at, if all.is_finite() { 1.0 / all } else { 0.0 })
}

/// The tokenizer.json that comes with the weights that program `m` in the
/// file `program` starts from.
pub fn own_tokenizer(program: &str, m: &Module) -> Option<PathBuf> {
    let dir = program_dir(program);
    let start = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let beside = match start {
        Some(weights) => model_file(crate::dir_of(&dir.join(weights)), TOKENIZER),
        None => model_file(dir, TOKENIZER),
    };
    beside.exists().then_some(beside)
}

/// Scores a model that learned conversations.
fn score_chats(
    o: Common,
    src: &str,
    m: &Module,
    files: &Files,
    opts: &Options,
) -> Result<(), String> {
    let beside = own_tokenizer(files.program, m);
    let mut o = o;
    o.tokenizer = o.tokenizer.or(beside.as_deref());
    let Some(tk_path) = o.tokenizer else {
        return Err("score needs --tokenizer with the tokenizer.json of the model".into());
    };
    let t = o.trainer(files.program, src, m, false)?;
    let tk = t.tokenizer().ok_or("the model has no tokenizer")?;
    let template = Told::find(tk_path, tk)?;
    let asked = files.asked();
    let train_chats = frugl_train::read_chats(&files.train)?;
    let system = shared_system(train_chats.iter().map(|c| &c.messages[..]));
    let columns = Columns::beside(files.program);
    let known = match &field_names(&train_chats)[..] {
        [] => None,
        _ => last_learned(&train_chats[0].messages).and_then(|a| fields(&a.0.content)),
    };
    let known = known.unwrap_or_default();
    let chats =
        read_questions(asked, system.as_deref(), true, columns.as_ref(), &known).map_err(|e| {
            match is_table(asked) {
                true => no_answers(e, files, opts.load, &o),
                false => e,
            }
        })?;
    let chats = as_spelled(&train_chats, chats);
    // The page is about the answers that the model writes, so it is also as
    // sure of these.
    let sure = opts.page.is_some();
    let look = o.look(m, program_dir(files.program));
    let questions = Questions::new(&t, look, &template, asked, chats, sure)?;
    if opts.wrong.is_some() && !sure && !questions.pictures.is_empty() {
        return Err(format!(
            "--wrong sorts texts, and the questions of {} are about pictures. Leave out --wrong",
            asked.display()
        ));
    }
    // A file may have examples that show no answer to a question.
    let train: Vec<Pair> = (train_chats.iter())
        .filter_map(|c| pairs_of(std::slice::from_ref(c), &files.train).ok()?.pop())
        .collect();
    has_new(&questions.pairs, &train, files, opts)?;
    let other = match opts.other {
        Some(path) => {
            let theirs = read_questions(path, None, false, columns.as_ref(), &known)
                .and_then(|c| pairs_of(&as_spelled(&train_chats, c), path));
            let theirs = theirs.map_err(|e| {
                format!("{e}\nIf the other tool gave no answer to a question write `none` there")
            })?;
            Some(answers_to(&questions.pairs, theirs, path, asked)?)
        }
        None => None,
    };
    let mut cut = Chats::new(files.train.display().to_string(), train_chats);
    let weights = o.sampling_weights(m);
    let (both, sorted) = match opts.wrong.filter(|_| !sure) {
        None => {
            let ask = |params: Params, what| {
                questions.ask(&o, &t, params, weights, what, (usize::MAX, None))
            };
            (ask_both(&t, m, files, opts, ask)?, Vec::new())
        }
        Some(_) => {
            let labels = Labels::new(&train, &questions.pairs, files, tk, &template)?;
            let mut prompts: Vec<Vec<u32>> =
                questions.prompts.iter().map(|p| p.prompt.clone()).collect();
            let kept = prompts.len();
            if let Some(new) = opts.new {
                // As the questions, or the promise would not be for these.
                let starts = || questions.chats.iter().map(|c| &c.messages[..]);
                let system = shared_system(starts());
                if system.is_none() && starts().any(|c| c[0].role == Role::System) {
                    return Err(format!(
                        "{}: the conversations do not all start with the same system message, so \
                         frugl cannot tell which one the new texts of --sort need. Give all of \
                         them the same one or none",
                        asked.display()
                    ));
                }
                same_words(&train, &questions.pairs, new)?;
                let new = new.rows.iter().map(|r| r.2.as_str());
                prompts.extend(new.map(|text| new_prompt(tk, &template, system.as_deref(), text)));
            }
            let ask = |params: Params, what| {
                // The model before training only stands next to the score.
                let all = if what == TRAINED {
                    &prompts[..]
                } else {
                    &prompts[..kept]
                };
                labels.pick(&o, &t, params, weights, what, all)
            };
            let mut both = ask_both(&t, m, files, opts, ask)?;
            let sorted = both.given.texts.split_off(kept);
            let sorted = (sorted.into_iter().zip(both.given.sure.split_off(kept))).collect();
            (both, sorted)
        }
    };

    let last = (opts.last)
        .map(|dir| by_last(&o, dir, asked, &questions.chats))
        .transpose()?;
    let context = t.shape[1];
    let mut tips = Vec::new();
    if cut.tokenize(tk, &template, context, usize::MAX).is_ok() && !cut.cut.is_empty() {
        tips.push(format!(
            "{} of the {} training examples have more than {context} tokens and were cut: set {}",
            cut.cut.len(),
            cut.conversations.len(),
            change(src, &["T"], "the context", context, 2 * context)
        ));
    }
    tips.extend(more_training(src, m, files, opts, &o));
    if questions.pictures.is_empty() {
        tips.push(
            "take a bigger model: `frugl fit Qwen/Qwen3-0.6B --task lora` says if that one fits \
             in memory"
                .into(),
        );
    }
    let longer = (questions.most > 0).then(|| {
        format!(
            "Set {} and train again, or make these texts shorter.",
            change(
                src,
                &["T"],
                "the context",
                context,
                questions.most.next_multiple_of(64)
            )
        )
    });
    let asked = questions.chats.iter().map(|c| &c.messages[..]);
    let next = chat_command(files.program, opts.load, &o, asked);
    let answers = Answered {
        pairs: questions.pairs,
        train,
        asked: questions.asked,
        both,
        last,
        sorted,
        other,
        skipped: questions.skipped,
        longer,
        tips,
        next,
    };
    answers.report(files, opts, m, &o)
}

/// The questions and answers of the file `path`, a table or conversations.
/// Those of a table get the system message `system`, and with `accepted` it leaves
/// out the answers that a column of it refuses. The model learned the columns
/// `learned` of another table and gives the fields `known`, if any.
fn read_questions(
    path: &Path,
    system: Option<&str>,
    accepted: bool,
    learned: Option<&Columns>,
    known: &[(String, Json)],
) -> Result<Vec<Conversation>, String> {
    if !is_table(path) {
        return frugl_train::read_chats(path);
    }
    let bytes = std::fs::read(path).map_err(|e| file_error(path, &e))?;
    let table = match crate::table::sheet(&bytes) {
        Some(sheet) => {
            let sheet = sheet.map_err(|e| format!("{}: {e}", path.display()))?;
            crate::table::Table::of_sheet(sheet)
        }
        None => {
            let text = frugl_train::read_text(path).map_err(|e| file_error(path, &e))?;
            crate::table::Table::of_text(&text)
        }
    };
    let (mut chats, named, say) =
        crate::app::examples::asked(table, system, accepted, learned, known)
            .map_err(|e| format!("{}: {}", path.display(), e.join("\n  ")))?;
    let questions = chats.iter_mut().filter_map(|c| {
        let asks = c.messages.iter_mut().find(|m| m.role == Role::User)?;
        Some((c.line, &mut asks.content))
    });
    crate::job::in_files(path, questions)?;
    let texts = (chats.iter()).flat_map(|c| c.messages.iter().map(|m| (c.line, &*m.content)));
    for said in crate::table::odd_texts(texts) {
        eprintln!("note: {}: {said}", path.display());
    }
    // Without them the names of the columns decide, so a person has to see which.
    if let (None, Some([text, label])) = (learned, &named) {
        eprintln!(
            "note: the model does not say which columns it learned, so the questions of {} are \
             those in {text:?} and the right answers those in {label:?}",
            path.display()
        );
    }
    if named.is_none() {
        eprintln!(
            "note: line {} of {} counts as a question. If it names the columns, call them \
             `question` and `answer`",
            chats[0].line,
            path.display()
        );
    }
    for said in say {
        eprintln!("note: {}: {said}", path.display());
    }
    Ok(chats)
}

/// The program, the trained model and the rows of the version in the folder
/// `dir`.
fn files_of(dir: &Path) -> [PathBuf; 4] {
    let at = |name: &str| dir.join(name);
    [
        at(folder::PROGRAM),
        folder::saved(dir),
        at("train.jsonl"),
        at("val.jsonl"),
    ]
}

/// `chats` with each label as the model learned it. `frugl new` makes one label of
/// those that differ in capitals, spaces and hyphens, so the model knows one. It
/// changes no fields, where `A 1` and `A1` can be two values.
fn as_spelled(learned: &[Conversation], mut chats: Vec<Conversation>) -> Vec<Conversation> {
    let answer = |c: &Conversation| Some(last_learned(&c.messages)?.0.content.clone());
    let answers: Vec<String> = learned.iter().filter_map(answer).collect();
    let answers: Vec<&str> = answers.iter().map(String::as_str).collect();
    if !are_labels(&answers) || answers.iter().any(|a| fields(a).is_some()) {
        return chats;
    }
    // Excel shows the label 1.0 as 1, so a whole number finds the only one with its value.
    let mut known: HashMap<String, HashSet<&str>> = HashMap::new();
    let mut numbers: HashMap<&str, HashSet<&str>> = HashMap::new();
    for a in answers {
        known.entry(spelling(a)).or_default().insert(a);
        if let Some(n) = whole(a) {
            numbers.entry(n).or_default().insert(a);
        }
    }
    for c in &mut chats {
        let Some(last) = c.messages.last_mut() else {
            continue;
        };
        let same = (known.get(&spelling(&last.content)))
            .or_else(|| numbers.get(whole(last.content.trim())?));
        if let Some(same) = same
            && let [one] = same.iter().collect::<Vec<_>>()[..]
        {
            last.content = one.to_string();
        }
    }
    chats
}

/// `chats` with the system message that a model learned in all of `learned`, or
/// without one if it learned none. The names of the labels are in it, so a new
/// version may have other words there.
fn as_learned(learned: &[Conversation], chats: &[Conversation]) -> Vec<Conversation> {
    let system = |c: &Conversation| c.messages.first().is_some_and(|m| m.role == Role::System);
    let own = shared_system(learned.iter().map(|c| &c.messages[..]));
    let mut asked = chats.to_vec();
    if own.is_none() && learned.iter().any(system) {
        return asked;
    }
    for c in &mut asked {
        if system(c) {
            c.messages.remove(0);
        }
        if let Some(own) = &own {
            c.messages.insert(0, Message::new(Role::System, own));
        }
    }
    asked
}

/// The answers of the last version in the folder `dir` to `chats`, the
/// conversations of the file `path`, or `None` for one that it learned. `o` has
/// the options of the new version.
fn by_last(
    o: &Common,
    dir: &Path,
    path: &Path,
    chats: &[Conversation],
) -> Result<Vec<Option<String>>, String> {
    let [program, load, ..] = files_of(dir);
    let program = program.display().to_string();
    let (src, m) = crate::program::program(&program)?;
    let train = m.train.as_ref().ok_or("the program has no train block")?;
    let learned = frugl_train::read_chats(&Files::new(&program, train, None, None).train)?;
    let known: HashSet<String> = learned.iter().map(|c| asks(&c.messages)).collect();
    let beside = own_tokenizer(&program, &m)
        .ok_or_else(|| format!("{} has no tokenizer.json", dir.display()))?;
    let mut old = Common::new();
    (old.backend, old.own_kernels, old.weights) = (o.backend, o.own_kernels, o.weights);
    (old.portable, old.gemm) = (o.portable, o.gemm);
    old.image_tokens = o.image_tokens;
    old.load = Some(&load);
    old.tokenizer = Some(&beside);
    old.temperature = 0.0;
    let t = old.trainer(&program, &src, &m, false)?;
    let template = Told::find(&beside, t.tokenizer().ok_or("the model has no tokenizer")?)?;
    let mut asked = as_learned(&learned, chats);
    let new: Vec<bool> = asked
        .iter()
        .map(|c| !known.contains(&asks(&c.messages)))
        .collect();
    let mut keep = new.iter();
    asked.retain(|_| keep.next() == Some(&true));
    let look = old.look(&m, program_dir(&program));
    let questions = Questions::new(&t, look, &template, path, asked, false)?;
    let params = open_params(&t, &load)?;
    let all = (usize::MAX, None);
    let given = questions.ask(&old, &t, params, old.sampling_weights(&m), LAST, all)?;
    let given = given.texts;
    // A question that is too long for it counts as wrong.
    let (mut given, mut fits) = (given.into_iter(), questions.asked.into_iter());
    let answer = |new: &bool| {
        new.then(|| match fits.next() {
            Some(true) => given.next().unwrap_or_default(),
            _ => report::UNASKED.into(),
        })
    };
    Ok(new.iter().map(answer).collect())
}

/// The most questions that [`exported`] asks.
const ASKED: usize = 200;

/// About how long it may take, in seconds. A test sets another time.
const ASKING: u64 = 120;
const ASKING_VAR: &str = "FRUGL_ASK_SECONDS";

/// Asks the trained model and the one in the file `gguf`, whose values are
/// `held`, the questions that the program keeps back, and says how many each
/// has right. `load` is the file of the trained model and `data` that of
/// `--data`. Ctrl-C ends the process with success, and so does a time in
/// which the models write no replies.
pub fn exported(
    path: &str,
    src: &str,
    m: &Module,
    [load, gguf]: [&Path; 2],
    data: Option<&Path>,
    held: Params,
) -> Result<String, String> {
    let train = m.train.as_ref().ok_or("the program has no train block")?;
    let files = Files::new(path, train, data, None);
    let asked = files.asked();
    if asked.extension().is_none_or(|e| e != "jsonl") {
        return Err(format!("{} holds no conversations", asked.display()));
    }
    has_answers(train, &files)?;
    let mut chats = frugl_train::read_chats(asked)?;
    let beside = own_tokenizer(path, m).ok_or("the model has no tokenizer.json")?;
    let mut o = Common::new();
    o.data = data;
    o.load = Some(load);
    o.tokenizer = Some(&beside);
    o.pick_backend(false);
    if o.backend == Some(Backend::Interp) {
        return Err("without a C compiler it takes too long".into());
    }
    let t = o.trainer(path, src, m, false)?;
    let tk = t.tokenizer().ok_or("the model has no tokenizer")?;
    let template = Told::find(&beside, tk)?;
    // One line that the score cannot use does not take it from the others.
    let mut left = chats.len();
    chats.retain(|c| pairs_of(std::slice::from_ref(c), asked).is_ok());
    left -= chats.len();
    // From all over the file, which may be sorted by its answers.
    frugl_train::Rng(0).shuffle(&mut chats);
    chats.truncate(ASKED);
    let look = o.look(m, program_dir(path));
    let questions = Questions::new(&t, look, &template, asked, chats, false)?;
    left += questions.skipped.len();
    let n = questions.prompts.len();
    if n == 0 {
        return Err(format!(
            "no line of {} has an answer to compare and fits in the {} tokens that the program \
             reads",
            asked.display(),
            t.shape[1]
        ));
    }
    let given = std::env::var(ASKING_VAR).ok().and_then(|s| s.parse().ok());
    let time = Duration::from_secs(given.unwrap_or(ASKING));
    crate::interrupt::end_well();
    eprintln!(
        "asking the trained model and the file up to {n} questions of {} for about {} s. The \
         file is ready: Ctrl-C ends here and keeps it",
        asked.display(),
        time.as_secs()
    );
    // The first replies alone can take longer.
    std::thread::spawn(move || {
        std::thread::sleep(time + Duration::from_secs(30));
        crate::interrupt::tell("note: the file has no score: the replies take too long here");
        crate::interrupt::exit_well();
    });
    let start = Instant::now();
    // The file first, so that only one of the two models is in memory.
    let half = (n, Some(start + time / 2));
    let theirs = questions
        .ask(&o, &t, held, Weights::Bf16, "the file", half)?
        .texts;
    let whole = (theirs.len(), Some(start + time));
    let params = open_params(&t, load)?;
    let ours = questions
        .ask(&o, &t, params, Weights::of(m), TRAINED, whole)?
        .texts;
    let done = ours.len();
    let name = |p: &Path| p.display().to_string();
    let mut text = report::exported(
        &questions.rights()[..done],
        [&ours, &theirs[..done]],
        &name(asked),
        &name(gguf),
    );
    let test = files.test.as_ref();
    if test.is_none_or(|test| frugl_train::same_file(test, &files.train)) {
        text += "\nThe model learned from these questions, so new ones are harder";
    }
    if done < n {
        text += &format!("\nThe time was up before the other {} questions", n - done);
    }
    if left > 0 {
        text += &format!(
            "\nLeft out {left} questions of {} that have no answer to compare or do not fit in the {} \
             tokens that the program reads",
            asked.display(),
            t.shape[1]
        );
    }
    Ok(text)
}

/// Scores a model that learned a question and its answer on each line.
fn score_lines(
    o: &Common,
    src: &str,
    m: &Module,
    t: &Trainer,
    files: &Files,
    opts: &Options,
) -> Result<(), String> {
    let context = t.shape[1];
    let reads = t.answers(0.0, o.seed, 1, o.device())?;
    let pairs = read_lines(files.asked(), reads.separator())?;
    let train = read_lines(&files.train, reads.separator())?;
    has_new(&pairs, &train, files, opts)?;
    let other = match opts.other {
        Some(path) => {
            let theirs = read_lines(path, reads.separator())?;
            Some(answers_to(&pairs, theirs, path, files.asked())?)
        }
        None => None,
    };
    let (mut questions, mut skipped) = (Vec::new(), Vec::new());
    let (mut longest, mut most) = (0, 0);
    for p in &pairs {
        // As `frugl chat` reads it.
        let read = reads.read(&p.question);
        let needs = reads.needs(&p.question, &p.right);
        let why = match &read {
            _ if needs > context => {
                most = most.max(needs);
                Some(format!(
                    "the question and its answer have {needs} characters and the model reads \
                     {context}"
                ))
            }
            Err(e) => Some(format!(
                "{e}, or put it on a line of {} and train again",
                files.train.display()
            )),
            Ok(_) => None,
        };
        match (why, read) {
            (None, Ok(read)) => {
                longest = longest.max(p.right.chars().count());
                questions.push(Some(read));
            }
            (why, _) => {
                skipped.push((p.line, why.unwrap_or_default()));
                questions.push(None);
            }
        }
    }
    let max = reply_tokens(longest);
    let all: Vec<(&String, &Pair)> = (questions.iter().zip(&pairs))
        .filter_map(|(q, pair)| Some((q.as_ref()?, pair)))
        .collect();
    // These models are small, so one answers a question after another as it
    // does in a chat. That also works without a KV cache.
    let ask = |params: Params, what| {
        let replies = |texts: Vec<String>, time| Replies {
            texts,
            sure: Vec::new(),
            time,
            at_once: 1,
        };
        if all.is_empty() {
            return Ok(replies(Vec::new(), Duration::ZERO));
        }
        let mut answers = t.answers(0.0, o.seed, max, o.device())?;
        let mut progress = Progress::new(what, all.len());
        with_logits(o, t, params, o.sampling_weights(m), |logits, cache| {
            let start = Instant::now();
            let texts: Result<_, String> = (all.iter())
                .map(|(q, pair)| {
                    let reply = answers.say(q, logits, cache, &mut |_| ())?;
                    progress.add(1);
                    Ok(given(&reply.text, reply.end, &pair.right, false))
                })
                .collect();
            Ok(replies(texts?, start.elapsed()))
        })
    };
    let both = ask_both(t, m, files, opts, ask)?;

    let mut tips = more_training(src, m, files, opts, o);
    tips.push("take a bigger model: double WIDTH, or whatever sets its size".into());
    let longer = (most > 0).then(|| {
        format!(
            "Set {} and train again, or make these lines shorter.",
            change(
                src,
                &["LOOK_BACK", "T"],
                "the characters it reads",
                context,
                most
            )
        )
    });
    let asked = questions.iter().map(Option::is_some).collect();
    let answers = Answered {
        pairs,
        train,
        asked,
        both,
        last: None,
        sorted: Vec::new(),
        other,
        skipped,
        longer,
        tips,
        next: saved_command("chat", files.program, opts.load, o),
    };
    answers.report(files, opts, m, o)
}

/// How to change a number of the program `src` from `now` to `to`: the first
/// of the constants `names` that it has, or if it has none `what` it is.
fn change(src: &str, names: &[&str], what: &str, now: usize, to: usize) -> String {
    let items = frugl_front::parse(src).map(|p| p.items).unwrap_or_default();
    let has = |name: &str| {
        (items.iter()).any(|i| matches!(i, frugl_front::Item::Const(c) if c.name.name == name))
    };
    let name = match names.iter().find(|n| has(n)) {
        Some(name) => format!("`{name}`"),
        None => what.to_string(),
    };
    format!("{name} from {now} to {to} in the program")
}

/// What to try for a model that has not learned its job: more examples and
/// more steps.
fn more_training(src: &str, m: &Module, files: &Files, opts: &Options, o: &Common) -> Vec<String> {
    let short = folder::command("train", files.program, opts.load, o.tokenizer);
    let mut again = short.filter(|_| o.data.is_none()).unwrap_or_else(|| {
        let paths = [
            ("--data", o.data),
            ("--tokenizer", o.tokenizer),
            ("--save", Some(opts.load)),
        ];
        let paths = paths.into_iter().filter_map(|(name, p)| Some((name, p?)));
        let paths =
            paths.map(|(name, p)| format!(" {name} {}", shell_arg(&p.display().to_string())));
        format!(
            "frugl train {}{}",
            shell_arg(files.program),
            paths.collect::<String>()
        )
    });
    // Plain Windows has no --detach.
    if !cfg!(windows) {
        again += " --detach";
    }
    let steps = m.train.as_ref().and_then(|t| t.steps).unwrap_or(0) as usize;
    let steps = match steps {
        0 => "train for twice the steps with --steps".into(),
        n => format!(
            "train for twice the steps: set {} and run `{again}`",
            change(src, &["STEPS"], "`steps`", n, 2 * n)
        ),
    };
    vec![
        format!(
            "add examples to {}, most of all like those it gets wrong",
            files.train.display()
        ),
        steps,
    ]
}

/// The questions with all their answers, ready to be counted.
struct Answered {
    pairs: Vec<Pair>,
    train: Vec<Pair>,
    /// Whether each question was asked. `both` has the answers to those that
    /// were.
    asked: Vec<bool>,
    both: Both,
    /// The answer of the last version to each question that it did not learn, if
    /// it was asked.
    last: Option<Vec<Option<String>>>,
    /// The label of each new text to sort and how sure the model is of it.
    sorted: Vec<(String, f64)>,
    /// The answers of another tool to all questions.
    other: Option<Vec<String>>,
    skipped: Vec<(usize, String)>,
    longer: Option<String>,
    tips: Vec<String>,
    /// The command to try next.
    next: String,
}

/// The right answers of `pairs`.
fn rights(pairs: &[Pair]) -> Vec<&str> {
    pairs.iter().map(|p| p.right.as_str()).collect()
}

/// The question of each of `pairs` and what its answer means.
fn questions(pairs: &[Pair]) -> Vec<(&str, String)> {
    (pairs.iter())
        .map(|p| {
            let right = match p.calls {
                true => p.right.clone(),
                false => meaning(&p.right),
            };
            (p.question.as_str(), right)
        })
        .collect()
}

/// What counting words does with questions before a training.
#[derive(PartialEq, Debug)]
pub struct ByWords {
    pub right: usize,
    pub of: usize,
    /// A right label, the wrong one that it gives and how often, for those that
    /// come more than once. The most frequent are first.
    pub mixed: Vec<(String, String, usize)>,
}

/// How many questions of `val` counting words gets right after it learned from
/// `train`, and how many there are. Both are the text of a file of
/// conversations. It is the count that `frugl score` gives for the same files.
/// `None` if the answers are not a few that come again, if a row has tools or
/// if it would take too long.
pub fn by_words(train: &str, val: &str) -> Option<ByWords> {
    let pairs = |text: &str| {
        let chats = frugl_train::parse_chats(text.as_bytes()).ok()?;
        pairs_of(&chats, Path::new("")).ok()
    };
    let (train, val) = (pairs(train)?, pairs(val)?);
    if train.iter().chain(&val).any(|p| p.calls) {
        return None;
    }
    let (learned, right) = (rights(&train), rights(&val));
    if !report::few(&learned, &right) {
        return None;
    }
    // Labels are named as the file has them.
    let names: HashMap<String, &str> = (right.iter().chain(&learned))
        .map(|l| (meaning(l), *l))
        .collect();
    let val = questions(&val);
    let asked: Vec<&str> = val.iter().map(|q| q.0).collect();
    let given = words::sort(&questions(&train), &asked)?;
    let right = given.iter().zip(&val).filter(|(g, q)| g.0 == q.1).count();
    let mut times: std::collections::BTreeMap<_, usize> = Default::default();
    for (g, q) in given.iter().zip(&val).filter(|(g, q)| g.0 != q.1) {
        *times.entry((names[&q.1], names[&g.0])).or_default() += 1;
    }
    let mut mixed: Vec<(String, String, usize)> = (times.into_iter())
        .filter(|m| m.1 > 1)
        .map(|((right, given), n)| (right.into(), given.into(), n))
        .collect();
    mixed.sort_by_key(|m| std::cmp::Reverse(m.2));
    Some(ByWords {
        right,
        of: val.len(),
        mixed,
    })
}

/// Writes the JSON lines `rows` to `out`. The report and the notes go on in the
/// files of the standard output and error, so a new file must not take the
/// place of one of these.
fn write_rows(out: &Path, rows: &str) -> Result<(), String> {
    if out == Path::new("/dev/stdout") {
        print!("{rows}");
        return Ok(());
    }
    #[cfg(unix)]
    {
        if is_open(out, "stdout", std::io::stdout()) {
            print!("{rows}");
            return Ok(());
        }
        if is_open(out, "stderr", std::io::stderr()) {
            // Not with `eprint`, as these are the bytes of a file.
            return (std::io::stderr().write_all(rows.as_bytes())).map_err(|e| file_error(out, &e));
        }
    }
    frugl_train::write_bytes(out, rows.as_bytes())
}

/// Whether `path` is the file of `stream`, as `/dev/fd/1` is and the name of
/// the file that the shell sends it to. macOS gives the file another device
/// under its names in `/dev`, so those count by themselves.
#[cfg(unix)]
fn is_open(path: &Path, name: &str, stream: impl std::os::fd::AsFd) -> bool {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;
    let fd = stream.as_fd();
    let number = format!("/dev/fd/{}", fd.as_raw_fd());
    if path == Path::new("/dev").join(name) || path == Path::new(&number) {
        return true;
    }
    let file = fd.try_clone_to_owned().map(std::fs::File::from);
    match (path.metadata(), file.and_then(|f| f.metadata())) {
        (Ok(a), Ok(b)) => (a.dev(), a.ino()) == (b.dev(), b.ino()),
        _ => false,
    }
}

impl Answered {
    fn report(self, files: &Files, opts: &Options, m: &Module, o: &Common) -> Result<(), String> {
        let known: HashSet<String> = (self.train.iter())
            .map(|p| same_question(&p.question))
            .collect();
        let (train, rights) = (rights(&self.train), rights(&self.pairs));
        // On the lines it learned from there is nothing to compare.
        let calls = self.pairs.iter().chain(&self.train).any(|p| p.calls);
        let few = files.test.is_some() && !calls && report::few(&train, &rights);
        let words = few.then(|| {
            let asked: Vec<&str> = self.pairs.iter().map(|p| p.question.as_str()).collect();
            words::sort(&questions(&self.train), &asked)
        });
        let mut words = words.flatten().into_iter().flatten();
        let near = match files.test.is_some() {
            true => near::near(&questions(&self.train), &questions(&self.pairs)),
            false => Some(Vec::new()),
        };
        let compared = near.is_some();
        let mut near = near.unwrap_or_default().into_iter();
        let untrained = self.both.untrained.is_some();
        let replies = self.both.given;
        let measured = Measured {
            seconds: replies.time.as_secs_f64(),
            asked: replies.texts.len(),
            at_once: replies.at_once,
            memory: self.both.memory,
        };
        let mut given = replies.texts.into_iter();
        let mut sure = replies.sure.into_iter();
        let mut before = self.both.untrained.unwrap_or_default().into_iter();
        let mut other = self.other.into_iter().flatten();
        let mut last = self.last.into_iter().flatten();
        let rows: Vec<Row> = (self.pairs.into_iter().zip(self.asked))
            .map(|(p, asked)| Row {
                near: near.next().unwrap_or(false),
                line: p.line,
                in_training: known.contains(&same_question(&p.question)),
                question: p.question,
                right: p.right.trim().to_string(),
                calls: p.calls,
                given: asked.then(|| given.next()).flatten(),
                untrained: asked.then(|| before.next()).flatten(),
                words: words.next(),
                last: last.next().flatten(),
                sure: asked.then(|| sure.next()).flatten(),
                other: other.next(),
            })
            .collect();
        let report = Report {
            rows: &rows,
            train: &train,
            test_file: files.asked().display().to_string(),
            train_file: files.train.display().to_string(),
            own: files.test.is_none(),
            compared,
            untrained,
            other: opts.other.map(|f| f.display().to_string()),
            skipped: &self.skipped,
            longer: self.longer,
            tips: self.tips,
        };
        let mut numbers = String::new();
        if let Some(page) = opts.page {
            let facts = facts(files, opts, m, o, measured)?;
            let mut made = Page::new(&report, &facts);
            frugl_train::write_bytes(page, made.html().as_bytes())?;
            numbers = made.json();
        }
        let mut text = report.text();
        if let Some(dir) = opts.last {
            let model = crate::sha256::file(opts.load).map_err(|e| file_error(opts.load, &e))?;
            let new = program_dir(files.program);
            text += &versions::compare(&rows, new, dir, opts.test, &model);
        }
        let mut cut = None;
        if let Some(wrong) = opts.wrong {
            let (said, found) = alone(&rows, wrong);
            text += &said;
            cut = found;
        }
        match (opts.out, opts.new) {
            (Some(out), Some(new)) => {
                let (table, alone) = table::sorted(new, &self.sorted, cut);
                write_rows(out, &table)?;
                text += &format!(
                    "sorted {} new texts into {}: {alone} answered alone, {} for a person\n",
                    self.sorted.len(),
                    out.display(),
                    self.sorted.len() - alone
                );
            }
            (Some(out), None) => {
                let lines: String = rows.iter().map(|r| r.json() + "\n").collect();
                write_rows(out, &(lines + &numbers))?;
                text += &format!(
                    "wrote every question and its answers to {}\n",
                    out.display()
                );
            }
            (None, _) => {}
        }
        if let Some(page) = opts.page {
            text += &format!(
                "wrote the page to {}. It is one file that opens in any browser and holds texts \
                 of the test\n",
                page.display()
            );
        }
        text += &format!("talk to it: {}\n", self.next);
        print(&text)
    }
}

/// The report on what the model can answer alone by `rows`. Those that it
/// learned, or nearly, promise nothing for new ones. A text that comes again
/// shows nothing more and counts once. Also the cut-off.
fn alone(rows: &[Row], wrong: f64) -> (String, Option<sure::Cut>) {
    let mut seen = HashSet::new();
    let rows: Vec<&Row> = (rows.iter())
        .filter(|r| !r.in_training && !r.near && seen.insert(same_question(&r.question)))
        .collect();
    let new = || rows.iter();
    // A text that it was not asked goes to a person.
    let model: Vec<_> = (new())
        .map(|r| (r.sure.unwrap_or(0.0), r.is_right(&r.given)))
        .collect();
    let words: Option<Vec<_>> = (new())
        .map(|r| (r.words.as_ref()).map(|w| (w.1, w.0 == meaning(&r.right))))
        .collect();
    sure::report(&model, words.as_deref(), wrong)
}

/// How the test was made, for its page.
fn facts(
    files: &Files,
    opts: &Options,
    m: &Module,
    o: &Common,
    mut measured: Measured,
) -> Result<Facts, String> {
    // The system may not count the buffers of Metal in the memory of the
    // process, so the page leaves it out there.
    if o.backend == Some(Backend::Metal) {
        measured.memory = None;
    }
    let start = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let start = start.map(|f| program_dir(files.program).join(f));
    let template = o.tokenizer.and_then(|t| {
        let beside = ["chat_template.jinja", "tokenizer_config.json"];
        (beside.map(|name| crate::dir_of(t).join(name)).into_iter()).find(|f| f.is_file())
    });
    let all = [
        ("The texts of the test", files.test.as_deref()),
        ("The texts that it learned from", Some(&*files.train)),
        ("The answers of the other tool", opts.other),
        ("What it learned", Some(opts.load)),
        ("The program of the model", Some(Path::new(files.program))),
        ("The model that it started from", start.as_deref()),
        ("Its tokenizer", o.tokenizer),
        ("Its chat template", template.as_deref()),
    ];
    let mut named = Vec::new();
    for (what, file) in all {
        // The model it started from may be gone after the training.
        if let Some(file) = file.filter(|f| f.is_file()) {
            let sum = crate::sha256::file(file).map_err(|e| file_error(file, &e))?;
            named.push((what, last_part(file), sum));
        }
    }
    let args = std::env::args().skip(1);
    let args: Vec<String> = args.map(|a| shell_arg(&last_part(Path::new(&a)))).collect();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    Ok(Facts {
        command: format!("frugl {}", args.join(" ")),
        date: page::day(now.map_or(0, |d| d.as_secs())),
        files: named,
        measured,
        processor: machine::processor(),
        cores: std::thread::available_parallelism().map_or(1, |n| n.get()),
        card: o.backend == Some(Backend::Cuda),
        other: opts.other.map(last_part),
        wrong: opts.wrong,
    })
}

/// `path` as the page shows it. A whole path or one that goes up can have the name
/// of the person who made the page in it, so only its last part is there.
fn last_part(path: &Path) -> String {
    let up = path
        .components()
        .any(|c| c == std::path::Component::ParentDir);
    let last = path.file_name().filter(|_| up || path.is_absolute());
    last.map_or(path.display().to_string(), |n| n.to_string_lossy().into())
}

fn print(text: &str) -> Result<(), String> {
    (std::io::stdout().write_all(crate::for_stdout(text).as_bytes()))
        .map_err(|e| format!("stdout: {}", frugl_train::io_message(&e)))
}

/// The loss of guessing each token of `text` that follows one of `idx`
/// from how often it did in `train`, a source of characters of `kinds`
/// kinds. Each pair counts once more than it comes, so that one that is
/// new has a chance too.
fn pairs_loss(train: &frugl_train::Tokens, kinds: usize, batches: &[frugl_train::Batch]) -> f64 {
    let mut pairs: HashMap<(u32, u32), f64> = HashMap::new();
    let mut firsts: HashMap<u32, f64> = HashMap::new();
    for i in 1..train.len() {
        let (a, b) = (train.get(i - 1), train.get(i));
        *pairs.entry((a, b)).or_default() += 1.0;
        *firsts.entry(a).or_default() += 1.0;
    }
    let (mut sum, mut n) = (0.0, 0);
    for (&a, &b) in batches.iter().flat_map(|b| b.idx.iter().zip(&b.tgt)) {
        let (a, b) = (a as u32, b as u32);
        let pair = pairs.get(&(a, b)).copied().unwrap_or(0.0) + 1.0;
        let first = firsts.get(&a).copied().unwrap_or(0.0) + kinds as f64;
        sum -= (pair / first).ln();
        n += 1;
    }
    sum / f64::from(n.max(1))
}

/// Scores a model that learned running text, which has no right answers:
/// its loss on text that it did not learn from.
fn score_text(
    o: &Common,
    src: &str,
    m: &Module,
    files: &Files,
    opts: &Options,
) -> Result<(), String> {
    for (option, given) in [
        ("-o", opts.out),
        ("--page", opts.page),
        ("--other", opts.other),
    ] {
        if given.is_some() {
            return Err(format!(
                "{option} is for questions and answers, but {} is running text",
                files.train.display()
            ));
        }
    }
    let Some(test) = &files.test else {
        return Err(format!(
            "{} is running text and the program keeps none back to test on. Add `val = \
             tokens(\"val.txt\", B, T)` to its `data` clause, or give a text that the model did \
             not learn from with --test FILE",
            files.train.display()
        ));
    };
    let mut t = o.trainer(files.program, src, m, true)?;
    // The score writes no text, and the models for that take long to compile.
    t.kv = Err("the score writes no text".into());
    let vocab = t.vocab.clone().ok_or("the program does not read text")?;
    let text = frugl_train::read_text(test).map_err(|e| file_error(test, &e))?;
    let [rows, context] = t.shape;
    let tokens = t.read_held_out(test)?;
    let learned = frugl_train::read_text(&files.train).map_err(|e| file_error(&files.train, &e))?;
    if learned.contains(text.trim()) {
        print(&format!(
            "warning: the text of {} is also in {}, so this is no test\n",
            test.display(),
            files.train.display()
        ))?;
    }
    let batches = tokens.len().div_ceil(rows * context).clamp(1, BATCHES);
    t.sources.push(("score".into(), Source::Tokens(tokens)));
    let eval = Eval {
        every: 1,
        on: "score".into(),
        batches: batches as u64,
    };
    let held = t.eval_batches(&eval);
    let Source::Tokens(train) = &t.sources[0].1 else {
        return Err("the program does not read running text".into());
    };
    let pairs = pairs_loss(train, vocab.len(), &held);
    t.eval = Some(eval);
    let compiled = match o.backend {
        Some(Backend::Interp) => None,
        _ => Some(o.build(&t, None)?),
    };
    // A run of no steps that evaluates first.
    let loss = |t: &Trainer, params: Params| -> Result<f64, String> {
        let mut run = RunOptions {
            seed: o.seed,
            eval_first: true,
            ..Default::default()
        };
        let mut val = None;
        let log = |l: &frugl_train::Log| val = l.val;
        match &compiled {
            Some(c) => drop(t.train_from(c, params, run, log)?),
            None => {
                run.from = Some(params.read_all()?);
                drop(t.run::<f32>(run, log)?);
            }
        }
        val.ok_or_else(|| "the model gave no loss".into())
    };
    let trained = loss(&t, open_params(&t, opts.load)?)?;
    let untrained = match opts.untrained {
        true => Some(loss(&t, start_params(&t, m, files)?)?),
        false => None,
    };
    let more = saved_command("sample", files.program, opts.load, o);
    let before = untrained.map_or(String::new(), |l| format!("before training: {l:.4}\n"));
    if let Some(n) = t.draft {
        // A table of pairs guesses only the next letter.
        return print(&format!(
            "loss {trained:.4} on {}, lower is better: that of the next letter and that of \
             guessing {n} letters at once, added\n{before}more text: {more}\n",
            test.display()
        ));
    }
    let mut s = format!(
        "loss {trained:.4} on {}, lower is better\ntable of letter pairs: {pairs:.4}\n{before}",
        test.display()
    );
    s += &format!(
        "The table guesses each letter from the one before it, as often as they come together in \
         {} (each pair counted once more).\n",
        files.train.display()
    );
    let better = trained < pairs * (1.0 - BETTER) && untrained.is_none_or(|u| trained < u);
    let worse = untrained.is_some_and(|u| trained > u);
    // One that knows its own text much better than new text learned a part of
    // it by heart. More text helps then, and more steps may not.
    let own = match better || worse {
        true => None,
        false => {
            t.eval.as_mut().expect("it was set above").on = t.sources[0].0.clone();
            let own = loss(&t, open_params(&t, opts.load)?)?;
            Some(own).filter(|own| *own < trained * (1.0 - BETTER))
        }
    };
    s += &match (better, own) {
        // More steps on the same text would make it even worse.
        (false, _) if worse => format!(
            "It is worse than before training. That happens when it learns a short text by \
             heart. To make it better add more text to {} or train for fewer steps with --steps \
             and score it again.\n",
            files.train.display()
        ),
        (false, Some(own)) => format!(
            "It is no better than the table. On {} its loss is {:.4} lower than on new text, so it \
             learned a part of that by heart. More text helps most. If the `val` losses of `frugl \
             train` rose at the end train for fewer steps with --steps, and if they still fell \
             for more.\n",
            files.train.display(),
            trained - own
        ),
        (true, _) => format!(
            "It learned more than which letter follows which: its loss is {:.4} lower. Read what \
             it writes before you say how good it is.\n",
            pairs - trained
        ),
        (false, None) => {
            let mut tips = more_training(src, m, files, opts, o);
            tips[0] = format!("add more text to {}", files.train.display());
            format!(
                "It is no better than the table. It has not learned the job yet.\nTo make it \
                 better try one of these and score it again:\n- {}\n",
                tips.join("\n- ")
            )
        }
    };
    s += &format!("more text: {more}\n");
    print(&s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_shows_no_folder_of_a_person() {
        let shown = |path: &str| last_part(Path::new(path));
        assert_eq!(shown("../../home/anna/run-1"), "run-1");
        assert_eq!(shown("mail2/val.jsonl"), "mail2/val.jsonl");
        let whole = std::env::temp_dir().join("anna").join("a.csv");
        assert_eq!(last_part(&whole), "a.csv");
        assert_eq!(shown("--page"), "--page");
    }

    /// A model of `frugl app` learned no system message, and one of `frugl new`
    /// learned one with the names of its labels.
    #[test]
    fn the_last_version_reads_what_it_learned() {
        let chats = |systems: &[Option<&str>]| -> Vec<Conversation> {
            let line = |s: &Option<&str>| crate::datafile::chat_line(*s, "q", "a") + "\n";
            let text: String = systems.iter().map(line).collect();
            frugl_train::parse_chats(text.as_bytes()).unwrap()
        };
        let new = chats(&[Some("new"), Some("new")]);
        for (learned, own) in [
            ([None, None], None),
            ([Some("old"); 2], Some("old")),
            // Two kinds of them give none to all questions.
            ([Some("old"), None], Some("new")),
        ] {
            for c in as_learned(&chats(&learned), &new) {
                let system = c.messages.first().filter(|m| m.role == Role::System);
                assert_eq!(system.map(|m| &m.content[..]), own);
                assert_eq!(c.messages.last(), new[0].messages.last());
            }
        }
        // A question without one is asked with it as well.
        let asked = as_learned(&chats(&[Some("old")]), &chats(&[None]));
        assert_eq!(asked[0].messages[0].content, "old");
    }

    /// A test in the words of a person has other capitals and hyphens.
    #[test]
    fn a_label_is_right_in_each_spelling_that_was_learned_as_one() {
        let chats = |labels: &[&str]| -> Vec<Conversation> {
            let line = |l: &&str| crate::datafile::chat_line(None, "q", l) + "\n";
            let text: String = labels.iter().map(line).collect();
            frugl_train::parse_chats(text.as_bytes()).unwrap()
        };
        let spelled = |learned: &[&str], test: &[&str]| -> Vec<String> {
            let all = as_spelled(&chats(&learned.repeat(4)), chats(test));
            all.iter().map(|c| c.messages[1].content.clone()).collect()
        };
        let test = ["Tech-Support", "TECH_SUPPORT", "bill", "tech"];
        let want = ["tech support", "tech support", "bill", "tech"];
        assert_eq!(spelled(&["tech support", "bill"], &test), want);
        // Two that the model knows apart stay apart.
        assert_eq!(spelled(&["tech support", "tech-support"], &test), test);
        // Excel shows 1.0 as 1 and pandas 1 as 1.0. Another label changes nothing.
        let learned = ["1.0", "1.5", "2"];
        assert_eq!(
            spelled(&learned, &["1", "1.5", "2.0", "?"]),
            ["1.0", "1.5", "2", "?"]
        );
        assert_eq!(spelled(&["1", "1.0"], &["1.0", "1"]), ["1.0", "1"]);
        // Fields are compared as they are.
        let test = [r#"{"code":"A1"}"#];
        assert_eq!(spelled(&[r#"{"code":"A 1"}"#], &test), test);
        // An answer that is no label stays as it is.
        let answers: Vec<String> = (0..9).map(|i| format!("tech {i}")).collect();
        let answers: Vec<&str> = answers.iter().map(String::as_str).collect();
        let all = as_spelled(&chats(&answers), chats(&["Tech1"]));
        assert_eq!(all[0].messages[1].content, "Tech1");
    }

    /// `frugl new` takes a table that names text files, so a score and a prediction
    /// have to read the files too.
    #[test]
    fn a_table_that_names_files_asks_what_is_in_them() {
        let dir = frugl_codegen_c::new_temp_dir("named-files").unwrap();
        std::fs::create_dir(dir.join("mails")).unwrap();
        for (name, text) in [("1.txt", "Where is it?\n"), ("2.md", "Too dear")] {
            std::fs::write(dir.join("mails").join(name), text).unwrap();
        }
        let table = dir.join("t.csv");
        std::fs::write(&table, "file,label\n1.txt,a\n2.md,b\n").unwrap();
        let read = || -> Result<Vec<String>, String> {
            let chats = read_questions(&table, Some("Sort."), true, None, &[])?;
            Ok((chats.iter().map(|c| c.messages[1].content.clone())).collect())
        };
        let texts = || {
            let path = table.to_str().unwrap();
            let read = crate::predict::Texts::open(path, Some("file"), None, &["predicted"])?;
            Ok::<_, String>(read.rows)
        };
        assert_eq!(read().unwrap(), ["Where is it?", "Too dear"]);
        let rows = texts().unwrap();
        assert_eq!(
            (&rows[0].1[0][..], &rows[0].2[..]),
            ("1.txt", "Where is it?")
        );
        std::fs::write(&table, "file,label\n1.txt,a\n2.md,b\n3.txt,b\n").unwrap();
        for e in [read().unwrap_err(), texts().map(|_| ()).unwrap_err()] {
            assert!(e.contains("line 4: there is no file \"3.txt\" in "), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_same_question_in_other_letters_is_the_same() {
        assert_eq!(same_question(" Play  a\tSONG\n"), "play a song");
        assert_ne!(same_question("play a song?"), "play a song");
    }

    #[test]
    fn the_words_before_each_text_are_found() {
        let all = |f: &dyn Fn(usize) -> String, n| (0..n).map(f).collect::<Vec<_>>();
        let ask = |i: usize| format!("Which label fits? Text: {}", ["bad", "bored", "é"][i % 3]);
        assert_eq!(same_start(&all(&ask, 20)), "Which label fits? Text: ");
        // A few texts can start alike by chance.
        assert_eq!(same_start(&all(&ask, 19)), "");
        // Half a word or a quote says nothing.
        assert_eq!(same_start(&all(&|i| format!("\"re{i}"), 20)), "");
        assert_eq!(same_start(&all(&|i| format!("{i} a"), 20)), "");
        assert_eq!(same_start(&[]), "");
    }

    #[test]
    fn a_label_is_written_as_most_of_them_are() {
        let learned = ["sad", "happy ", "Happy", "happy", "HAPPY", "sad"];
        assert_eq!(spelled(&learned), ["happy", "sad"]);
        assert_eq!(spelled(&["b", "B", "a"]), ["B", "a"]);
    }

    #[test]
    fn counting_words_has_a_count_before_the_training() {
        let file = |rows: &[(&str, &str)]| -> String {
            let line = |(q, a): &(&str, &str)| {
                format!(
                    r#"{{"messages": [{{"role": "system", "content": "s"}}, {{"role": "user", "content": "{q}"}}, {{"role": "assistant", "content": "{a}"}}]}}"#
                ) + "\n"
            };
            rows.iter().map(line).collect()
        };
        let train = [
            ("play a song", "music"),
            ("play some jazz", "music"),
            ("play the drums", "music"),
            ("will it rain", "weather"),
            ("is it cold", "weather"),
            ("will it snow", "weather"),
        ];
        // The words of the last one point to the other label.
        let val = [
            ("some song", "Music."),
            ("rain or snow", "weather"),
            ("play in the sun", "weather"),
        ];
        let words = by_words(&file(&train), &file(&val)).unwrap();
        assert_eq!((words.right, words.of), (2, 3));
        assert!(words.mixed.is_empty());
        // The same mistake twice shows two labels that are hard to tell apart.
        let again = [
            &val[..],
            &[("play the jazz", "weather"), ("a drums song", "music")],
        ]
        .concat();
        let words = by_words(&file(&train), &file(&again)).unwrap();
        let mixed = ("weather".to_string(), "music".to_string(), 2);
        assert_eq!((words.right, words.of, words.mixed), (3, 5, vec![mixed]));
        // Answers that all differ are nothing to pick from.
        let free = train.map(|(q, _)| (q, q));
        assert_eq!(by_words(&file(&free), &file(&val)), None);
    }

    #[test]
    fn a_number_is_named_as_in_the_program() {
        let steps = |src| change(src, &["STEPS"], "`steps`", 5, 10);
        let named = steps("const A = 1;  const STEPS = 5;");
        assert_eq!(named, "`STEPS` from 5 to 10 in the program");
        let other = steps("// const STEPS\nconst STEPS_ALL = 5;");
        assert_eq!(other, "`steps` from 5 to 10 in the program");
    }

    /// In "abab" b follows a 2 times of 2 and a follows b once of once.
    #[test]
    fn the_table_of_pairs_gives_the_loss_of_its_counts() {
        let train = vec![0u16, 1, 0, 1].into();
        let batch = frugl_train::Batch {
            idx: vec![0.0, 1.0],
            tgt: vec![1.0, 1.0],
            mask: None,
            adv: None,
        };
        let want = -((3.0f64 / 4.0).ln() + (1.0f64 / 3.0).ln()) / 2.0;
        assert!((pairs_loss(&train, 2, &[batch]) - want).abs() < 1e-12);
    }

    fn chats(text: &str) -> Vec<Conversation> {
        frugl_train::parse_chats(text.as_bytes()).unwrap()
    }

    /// A conversation with tools is scored on the last learned reply. A tool
    /// call is kept as the call. Text after a tool result stays text.
    #[test]
    fn a_conversation_with_tools_keeps_the_last_learned_reply() {
        let call = r#"{"tools": [{"type": "function", "function": {"name": "get_weather"}}], "messages": [{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}]}"#;
        let pairs = pairs_of(&chats(call), Path::new("t.jsonl")).unwrap();
        assert!(pairs[0].calls);
        assert!(pairs[0].right.contains("get_weather"), "{}", pairs[0].right);
        assert!(pairs[0].right.contains("Paris"), "{}", pairs[0].right);

        let after = r#"{"tools": [{"type": "function", "function": {"name": "get_weather"}}], "messages": [{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}, {"role": "tool", "content": "18 degrees"}, {"role": "assistant", "content": "It is 18 degrees in Paris."}]}"#;
        let pairs = pairs_of(&chats(after), Path::new("t.jsonl")).unwrap();
        assert!(!pairs[0].calls);
        assert_eq!(pairs[0].right, "It is 18 degrees in Paris.");
    }
}
