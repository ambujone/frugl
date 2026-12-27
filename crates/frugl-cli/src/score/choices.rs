//! `frugl score MODEL --choices FILE`: multiple-choice questions scored by
//! the log-likelihood of each choice, as lm-evaluation-harness scores
//! HellaSwag, ARC and MMLU.
//!
//! The model reads the question and then each choice after a space. The
//! score of a choice is the sum of the log probabilities of its tokens.
//! `acc` counts the questions whose right choice has the highest score,
//! and `acc_norm` those whose right choice has the highest score per
//! character of the choice.

use super::Progress;
use crate::chat::ChatModel;
use crate::help::unknown_option;
use crate::options::{Common, check_output, check_writable, num};
use crate::sample::{SAMPLE_ROWS, open_params, with_logits, with_row_logits};
use crate::{file_error, hub};
use frugl_train::json::Json;
use frugl_train::{Feed, Feeds, Kv, Logits, Params, RowLogits, Tokenizer, Trainer, Weights};
use std::ops::Range;
use std::path::Path;

/// The most tokens that a model directory reads, as lm-evaluation-harness
/// reads at most 2048 by default.
const CONTEXT: usize = 2048;

/// The choices that run at once, each in a row of the model.
const ROWS: usize = SAMPLE_ROWS;

/// A question of the file with its choices and the index of the right one.
#[derive(Debug, PartialEq)]
pub struct Question {
    pub line: usize,
    pub question: String,
    pub choices: Vec<String>,
    pub answer: usize,
}

/// The questions of `text`, a JSON object on each line with `question`,
/// `choices` and `answer`, the index of the right choice from 0. Empty
/// lines are skipped.
pub fn parse_questions(text: &str) -> Result<Vec<Question>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line_no = i + 1;
        if line.trim().is_empty() {
            continue;
        }
        let at = |e: &str| format!("line {line_no}: {e}");
        let j = Json::parse(line.as_bytes()).map_err(|e| at(&e))?;
        let question = (j.get("question").and_then(Json::as_str))
            .ok_or_else(|| at("needs `question`, a string"))?;
        let choices: Vec<String> = match j.get("choices") {
            Some(Json::Arr(a)) => (a.iter())
                .map(|c| c.as_str().map(str::to_string))
                .collect::<Option<_>>()
                .ok_or_else(|| at("every one of `choices` must be a string"))?,
            _ => return Err(at("needs `choices`, a list of strings")),
        };
        if choices.len() < 2 {
            return Err(at("needs at least two `choices`"));
        }
        let answer = (j.get("answer").and_then(Json::as_u64))
            .ok_or_else(|| at("needs `answer`, the index of the right choice from 0"))?;
        let answer = usize::try_from(answer).unwrap_or(usize::MAX);
        if answer >= choices.len() {
            return Err(at(&format!(
                "`answer` is {answer} and the {} choices count from 0",
                choices.len()
            )));
        }
        out.push(Question {
            line: line_no,
            question: question.to_string(),
            choices,
            answer,
        });
    }
    if out.is_empty() {
        return Err("no questions".into());
    }
    Ok(out)
}

/// The tokens of `question` and of each of its choices after a space, as
/// lm-evaluation-harness splits them: the whitespace at the end of the
/// question goes to the choice, the question is encoded alone, and a choice
/// gets the tokens of the whole text after as many tokens as the question
/// has. The question starts with the tokens that the tokenizer puts before a
/// text, such as Gemma's `<bos>`, unless it has them itself. A question
/// without tokens is the start token.
pub fn encode(tk: &Tokenizer, q: &Question) -> Result<(Vec<u32>, Vec<Vec<u32>>), char> {
    let encoder = tk.encoder();
    let context = q.question.trim_end();
    let spaces = &q.question[context.len()..];
    let mut ctx = encoder.encode(context)?;
    let mut choices = Vec::with_capacity(q.choices.len());
    for c in &q.choices {
        let whole = encoder.encode(&format!("{context}{spaces} {c}"))?;
        choices.push(whole[ctx.len().min(whole.len())..].to_vec());
    }
    let before = tk.around().map_or(&[][..], |a| &a.0);
    if ctx.is_empty() {
        ctx.push(tk.start);
    } else if !ctx.starts_with(before) {
        ctx.splice(0..0, before.iter().copied());
    }
    Ok((ctx, choices))
}

/// `ln p(k)` for the logits `row` of `classes` classes.
fn log_prob(row: &[f64], classes: usize, k: u32) -> f64 {
    let row = &row[..classes.min(row.len())];
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = row.iter().map(|&x| (x - max).exp()).sum();
    row.get(k as usize)
        .map_or(f64::NEG_INFINITY, |&x| x - max - sum.ln())
}

/// The sum of the log probabilities of the tokens of each of `choices`
/// after the tokens `ctx`, for a model that reads `t` tokens and predicts
/// `classes`. With `cache` the model keeps a KV cache: it reads the
/// question once and each choice a token at a time after it. A choice
/// longer than the context reads only the last tokens of the question
/// before it. `None` for a choice with more than `t` tokens.
pub fn choice_scores(
    logits: &mut Logits,
    cache: bool,
    t: usize,
    classes: usize,
    ctx: &[u32],
    choices: &[Vec<u32>],
) -> Result<Vec<Option<f64>>, String> {
    // The first token of the question in the window that the model last
    // read in full, the logits after it and whether the model saved its
    // state after it, as a recurrent model or one with sliding
    // windows does.
    let mut read: Option<(usize, Vec<f64>, bool)> = None;
    let mut out = Vec::with_capacity(choices.len());
    for c in choices {
        if c.is_empty() || c.len() > t {
            out.push(None);
            continue;
        }
        let start = (ctx.len() + c.len() - 1).saturating_sub(t);
        let window = &ctx[start..];
        let mut sum;
        if cache {
            match &read {
                Some((s, row, saved)) if *s == start => {
                    if *saved {
                        logits.restore(0)?;
                    }
                    sum = log_prob(row, classes, c[0]);
                }
                _ => {
                    let row = logits.logits(Feed::Window(window, 0))?;
                    let saved = logits.save(0)?;
                    sum = log_prob(&row, classes, c[0]);
                    read = Some((start, row, saved));
                }
            }
            for i in 1..c.len() {
                let row = logits.logits(Feed::Next(c[i - 1], window.len() + i - 1))?;
                sum += log_prob(&row, classes, c[i]);
            }
        } else {
            let mut tokens = window.to_vec();
            sum = 0.0;
            for &k in c {
                sum += log_prob(&logits.logits(Feed::Window(&tokens, 0))?, classes, k);
                tokens.push(k);
            }
        }
        out.push(Some(sum));
    }
    Ok(out)
}

/// The choices that a row reads after one window.
struct Ask {
    items: Range<usize>,
    /// The tokens to read after the window, choice after choice.
    steps: Vec<Step>,
}

/// A token of the choice `item` that is read at the position `at` to
/// predict `next`.
struct Step {
    token: u32,
    at: usize,
    item: usize,
    next: u32,
}

/// The sum of the log probabilities of the tokens of each choice of
/// `items` after its window of question tokens, for a model of `rows` rows
/// at once that predicts `classes`. Each row reads a window once and then,
/// a token at a time, each of the choices that follow it in `items` with
/// the same window. It keeps the tokens that its next window starts with, as
/// the instructions and examples before every question of a file. Every
/// window and choice must have a token and fit in the model's context
/// together, but for the last token of the choice. With `back` the cache of a
/// row goes back only as far as [`Kv::goes_back`] says, which must be enough
/// for every choice. `done` gets the number of items of each group of rows
/// when they are scored.
pub fn row_scores(
    logits: &mut RowLogits,
    rows: usize,
    classes: usize,
    back: bool,
    items: &[(&[u32], &[u32])],
    mut done: impl FnMut(usize),
) -> Result<Vec<f64>, String> {
    let mut asks: Vec<Ask> = Vec::new();
    for (item, &(w, c)) in items.iter().enumerate() {
        if asks.last().is_none_or(|a| items[a.items.start].0 != w) {
            asks.push(Ask {
                items: item..item,
                steps: Vec::new(),
            });
        }
        let ask = asks.last_mut().expect("one is there");
        ask.items.end = item + 1;
        ask.steps.extend((1..c.len()).map(|k| Step {
            token: c[k - 1],
            at: w.len() + k - 1,
            item,
            next: c[k],
        }));
    }
    // Questions with about as many tokens to read share a group, so that few
    // rows wait for the longest.
    let window = |a: &Ask| items[a.items.start].0;
    asks.sort_by_key(|a| (a.steps.len(), window(a).len()));
    let mut out = vec![0.0; items.len()];
    let mut held: Vec<&[u32]> = vec![&[]; rows];
    // The tokens that each row has read since it last read from position 0.
    let mut tops = vec![0; rows];
    for group in asks.chunks(rows) {
        // A row without a question reads the first token of the first window.
        let spare = &window(&group[0])[..1];
        let windows: Vec<(&[u32], usize)> = (0..rows)
            .map(|r| {
                let w = group.get(r).map_or(spare, window);
                let same = w.iter().zip(held[r]).take_while(|(a, b)| a == b).count();
                let same = same.min(w.len() - 1);
                match back && !Kv::goes_back(tops[r], same) {
                    true => (w, 0),
                    false => (w, same),
                }
            })
            .collect();
        for (top, &(w, same)) in tops.iter_mut().zip(&windows) {
            *top = w.len().max(if same == 0 { 0 } else { *top });
        }
        let row = |all: &[f64], r: usize| -> Vec<f64> {
            let width = all.len() / rows;
            all[r * width..(r + 1) * width].to_vec()
        };
        let first = logits(Feeds::Windows(&windows))?;
        for (r, ask) in group.iter().enumerate() {
            let first = row(&first, r);
            for i in ask.items.clone() {
                out[i] = log_prob(&first, classes, items[i].1[0]);
            }
        }
        let longest = group.iter().map(|a| a.steps.len()).max().unwrap_or(0);
        for k in 0..longest {
            // A row that is done reads its last token again where it
            // already read it, which leaves its cache as it was.
            let feeds: Vec<(u32, usize)> = (0..rows)
                .map(|r| {
                    let steps = group.get(r).map_or(&[][..], |a| &a.steps);
                    match steps.get(k).or(steps.last()) {
                        Some(s) => (s.token, s.at),
                        None => (windows[r].0[windows[r].0.len() - 1], windows[r].0.len() - 1),
                    }
                })
                .collect();
            let next = logits(Feeds::Next(&feeds))?;
            for (top, &(_, at)) in tops.iter_mut().zip(&feeds) {
                *top = (*top).max(at + 1);
            }
            for (r, ask) in group.iter().enumerate() {
                if let Some(s) = ask.steps.get(k) {
                    out[s.item] += log_prob(&row(&next, r), classes, s.next);
                }
            }
        }
        held = windows.iter().map(|w| w.0).collect();
        done(group.iter().map(|a| a.items.len()).sum());
    }
    Ok(out)
}

/// The index of the first highest of `scores`.
pub fn best(scores: impl Iterator<Item = f64>) -> usize {
    let mut at = (0, f64::NEG_INFINITY);
    for (i, s) in scores.enumerate() {
        if s > at.1 {
            at = (i, s);
        }
    }
    at.0
}

/// What one question got.
struct Scored {
    line: usize,
    answer: usize,
    scores: Vec<f64>,
    picked: usize,
    picked_norm: usize,
}

/// The share of `right` of `n` and its standard error, as
/// lm-evaluation-harness gives it.
fn share(right: usize, n: usize) -> (f64, f64) {
    let p = right as f64 / n as f64;
    let err = match n {
        0 | 1 => 0.0,
        _ => (p * (1.0 - p) / (n - 1) as f64).sqrt(),
    };
    (p, err)
}

/// The sum of the log probabilities of the tokens of each choice after its
/// prompt, for the model of `t` with `params`, stored as `weights`. Each of
/// `asked` is a prompt with its choices. `what` the model is goes into the
/// progress. `None` for a prompt with a choice that the model cannot read.
pub fn sums(
    o: &Common,
    t: &Trainer,
    params: Params,
    weights: Weights,
    what: &'static str,
    asked: &[(Vec<u32>, Vec<Vec<u32>>)],
) -> Result<Vec<Option<Vec<f64>>>, String> {
    let (window, classes) = (t.shape[1], t.classes());
    let mut progress = Progress::new(what, asked.len());
    // A row goes back to the end of its question after each choice.
    let back = t.has_window();
    let near = |c: &Vec<u32>| !back || Kv::goes_back(c.len(), 1);
    if !t.runs_rows(ROWS) || !asked.iter().all(|(_, c)| c.iter().all(near)) {
        return with_logits(o, t, params, weights, |logits, cache| {
            let mut all = Vec::with_capacity(asked.len());
            for (ctx, choices) in asked {
                let scores = choice_scores(logits, cache, window, classes, ctx, choices)?;
                progress.add(1);
                all.push(scores.into_iter().collect::<Option<Vec<f64>>>());
            }
            Ok(all)
        });
    }
    // The choices of many questions at once, in rows of the model.
    let fits = |(ctx, choices): &(Vec<u32>, Vec<Vec<u32>>)| {
        choices.iter().all(|c| !c.is_empty() && c.len() <= window) && !ctx.is_empty()
    };
    let mut items = Vec::new();
    let mut fitting = 0;
    for (ctx, choices) in asked.iter().filter(|e| fits(e)) {
        for c in choices {
            let start = (ctx.len() + c.len() - 1).saturating_sub(window);
            items.push((&ctx[start..], &c[..]));
        }
        fitting += 1;
    }
    let mut sums = with_row_logits(o, t, params, weights, ROWS, |logits| {
        let mut scored_items = 0;
        // The questions are as far as their share of the choices.
        let of = items.len().max(1);
        row_scores(logits, ROWS, classes, back, &items, |n| {
            scored_items += n;
            let now = scored_items * fitting / of;
            progress.add(now - progress.done);
        })
    })?
    .into_iter();
    Ok((asked.iter())
        .map(|e| match fits(e) {
            true => Some(sums.by_ref().take(e.1.len()).collect()),
            false => None,
        })
        .collect())
}

/// `frugl score MODEL --choices FILE`.
pub fn command(path: &str, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = 0.0;
    let (mut file, mut out, mut context, mut limit) = (None, None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--choices" => file = Some(Path::new(rest.next().ok_or("--choices needs a file")?)),
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--context" => match num("--context", rest.next())? {
                0 => return Err("--context must be a positive integer".into()),
                n => context = Some(n as usize),
            },
            "--limit" => match num("--limit", rest.next())? {
                0 => return Err("--limit must be a positive integer".into()),
                n => limit = Some(n as usize),
            },
            "--temperature" | "--prompt" | "--data" => return Err(unknown_option("score", a)),
            _ if o.parse(a, &mut rest)? => {}
            _ => return Err(unknown_option("score", a)),
        }
    }
    let file = file.ok_or("score with --choices needs a file")?;
    let text = frugl_train::read_text(file).map_err(|e| file_error(file, &e))?;
    let mut questions = parse_questions(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    questions.truncate(limit.unwrap_or(usize::MAX));
    if path.ends_with(".frugl") && o.tokenizer.is_none() {
        return Err(
            "score with --choices needs --tokenizer with the model's tokenizer.json".into(),
        );
    }
    let path = &hub::local(path, hub::Need::Text)?;
    o.pick_backend(false);
    let dir = Path::new(path).is_dir();
    let tk_file =
        (o.tokenizer).map_or_else(|| Path::new(path).join("tokenizer.json"), Path::to_path_buf);
    let tk = Tokenizer::read(&tk_file)?;
    let mut encoded = Vec::with_capacity(questions.len());
    for q in &questions {
        let e = encode(&tk, q).map_err(|c| {
            format!(
                "{}:{}: the tokenizer has no token for {c:?}",
                file.display(),
                q.line
            )
        })?;
        encoded.push(e);
    }
    // A model directory reads as many tokens as the longest question and
    // choice need, up to the most that lm-evaluation-harness reads.
    let longest = (encoded.iter())
        .flat_map(|(ctx, choices)| choices.iter().map(|c| ctx.len() + c.len().max(1) - 1))
        .max()
        .unwrap_or(1);
    let context = context.or(dir.then(|| longest.next_multiple_of(64).min(CONTEXT)));
    let m = ChatModel::find("score", path, &o, context, 0, true)?;
    o.load = Some(&m.load);
    o.tokenizer = m.tokenizer.as_deref();
    let weights = o.sampling_weights(&m.module);
    let t = o.trainer(&m.program, &m.src, &m.module, false)?;
    if let Some(out) = out {
        check_output("-o", out, (&m.program, &m.module), &o, &[&m.load, file])?;
        check_writable(out)?;
    }
    let window = t.shape[1];
    let params = open_params(&t, &m.load)?;
    let scores = sums(&o, &t, params, weights, "the model", &encoded)?;
    let (mut scored, mut skipped) = (Vec::new(), Vec::new());
    for (q, scores) in questions.iter().zip(scores) {
        let Some(scores) = scores else {
            skipped.push(q.line);
            continue;
        };
        // Without this the first choice of each question would win.
        if scores.iter().any(|s| s.is_nan()) {
            return Err(format!(
                "{}: the scores of the choices on line {} of {} are not numbers (NaN), so the \
                 model is broken. Look for `nan` in what `frugl train` printed, or take an \
                 earlier save or another --weights",
                m.load.display(),
                q.line,
                file.display()
            ));
        }
        let per_char =
            (scores.iter().zip(&q.choices)).map(|(s, c)| s / c.chars().count().max(1) as f64);
        scored.push(Scored {
            line: q.line,
            answer: q.answer,
            picked: best(scores.iter().copied()),
            picked_norm: best(per_char),
            scores,
        });
    }
    if let Some(out) = out {
        write_scores(out, &scored)?;
    }
    report(file, &questions, &scored, &skipped, window);
    Ok(())
}

/// Writes a JSON line for each question of `scored` to `out`.
fn write_scores(out: &Path, scored: &[Scored]) -> Result<(), String> {
    let mut text = String::new();
    for s in scored {
        let scores: Vec<String> = (s.scores.iter())
            .map(|x| match x.is_finite() {
                true => format!("{x}"),
                false => "null".into(),
            })
            .collect();
        text += &format!(
            "{{\"line\": {}, \"answer\": {}, \"picked\": {}, \"picked_norm\": {}, \
             \"logprobs\": [{}]}}\n",
            s.line,
            s.answer,
            s.picked,
            s.picked_norm,
            scores.join(", ")
        );
    }
    super::write_rows(out, &text)
}

/// Prints the accuracy of `scored`, the questions of `file`.
fn report(file: &Path, questions: &[Question], scored: &[Scored], skipped: &[usize], t: usize) {
    let n = scored.len();
    let right = scored.iter().filter(|s| s.picked == s.answer).count();
    let norm = scored.iter().filter(|s| s.picked_norm == s.answer).count();
    let chance: f64 = (questions.iter())
        .filter(|q| !skipped.contains(&q.line))
        .map(|q| 1.0 / q.choices.len() as f64)
        .sum::<f64>()
        / n.max(1) as f64;
    println!("{}: {n} questions", file.display());
    for (name, k) in [("acc", right), ("acc_norm", norm)] {
        let (p, err) = share(k, n);
        println!("{name:<9} {p:.4} ± {err:.4}  ({k} of {n} right)");
    }
    println!("{:<9} {chance:.4}  (a random choice)", "chance");
    if !skipped.is_empty() {
        let lines: Vec<String> = skipped.iter().map(usize::to_string).collect();
        println!(
            "skipped lines {}: a choice has more than the {t} tokens that the model reads. \
             --context sets how many it reads",
            lines.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn questions_are_read_with_their_choices() {
        let text = "{\"question\": \"Q: 1+1?\\nA:\", \"choices\": [\"2\", \"3\"], \"answer\": 0}\n\n\
                    {\"question\": \"x\", \"choices\": [\"a\", \"b\", \"c\"], \"answer\": 2}\n";
        let qs = parse_questions(text).unwrap();
        assert_eq!(qs.len(), 2);
        assert_eq!(qs[0].question, "Q: 1+1?\nA:");
        assert_eq!(qs[1].line, 3);
        assert_eq!(qs[1].answer, 2);
        for (bad, why) in [
            (
                r#"{"choices": ["a", "b"], "answer": 0}"#,
                "needs `question`",
            ),
            (r#"{"question": "q", "choices": ["a"], "answer": 0}"#, "two"),
            (
                r#"{"question": "q", "choices": ["a", 1], "answer": 0}"#,
                "string",
            ),
            (
                r#"{"question": "q", "choices": ["a", "b"], "answer": 2}"#,
                "count from 0",
            ),
            (
                r#"{"question": "q", "choices": ["a", "b"]}"#,
                "needs `answer`",
            ),
        ] {
            let e = parse_questions(bad).unwrap_err();
            assert!(e.starts_with("line 1: ") && e.contains(why), "{e}");
        }
        assert_eq!(parse_questions("\n").unwrap_err(), "no questions");
    }

    #[test]
    fn the_scores_are_log_probabilities() {
        let row = [0.0, 0.0, f64::NEG_INFINITY, 5.0];
        assert!((log_prob(&row, 2, 1) - 0.5f64.ln()).abs() < 1e-12);
        assert_eq!(log_prob(&row, 2, 2), f64::NEG_INFINITY);
        assert_eq!(best([1.0, 3.0, 3.0].into_iter()), 1);
        let (p, err) = share(1, 4);
        assert_eq!(p, 0.25);
        assert!((err - (0.25f64 * 0.75 / 3.0).sqrt()).abs() < 1e-12);
    }

    /// A model of 4 tokens whose next token is always the one after the
    /// last it read: probability 1/2 for it and 1/6 for each other.
    fn next_after(feed: Feed) -> Result<Vec<f64>, String> {
        let last = match feed {
            Feed::Window(w, _) => *w.last().unwrap(),
            Feed::Next(k, _) => k,
        };
        let mut row = vec![0.0; 6];
        row[(last as usize + 1) % 4] = 3f64.ln();
        Ok(row)
    }

    /// A recurrent model, whose state is the sum of the tokens it read:
    /// probability 1/2 for the token after that sum.
    #[derive(Default)]
    struct Recurrent {
        sum: u32,
        saved: u32,
    }

    impl frugl_train::Predict for Recurrent {
        fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
            match feed {
                Feed::Window(w, _) => self.sum = w.iter().sum(),
                Feed::Next(k, _) => self.sum += k,
            }
            next_after(Feed::Next(self.sum, 0))
        }

        fn save(&mut self, _: usize) -> Result<bool, String> {
            self.saved = self.sum;
            Ok(true)
        }

        fn restore(&mut self, _: usize) -> Result<(), String> {
            self.sum = self.saved;
            Ok(())
        }
    }

    #[test]
    fn a_choice_does_not_read_the_choice_before_it() {
        let choices = [vec![2, 0], vec![2, 0]];
        let mut model = Recurrent::default();
        let s = choice_scores(&mut model, true, 5, 4, &[0, 1], &choices).unwrap();
        assert_eq!(s[0], s[1]);
        assert!((s[0].unwrap() - 2.0 * 0.5f64.ln()).abs() < 1e-12, "{s:?}");
    }

    #[test]
    fn a_choice_scores_the_same_with_and_without_a_cache() {
        let (half, sixth) = (0.5f64.ln(), (1.0f64 / 6.0).ln());
        let ctx = [0, 1];
        let choices = [vec![2, 3], vec![3], vec![2, 3, 0, 1, 2], vec![2]];
        for cache in [true, false] {
            let mut model = next_after;
            let s = choice_scores(&mut model, cache, 5, 4, &ctx, &choices).unwrap();
            let s: Vec<f64> = s.into_iter().map(Option::unwrap).collect();
            assert!((s[0] - 2.0 * half).abs() < 1e-12, "{s:?}");
            assert!((s[1] - sixth).abs() < 1e-12, "{s:?}");
            // The question moves out of a window of 5 tokens.
            assert!((s[2] - 5.0 * half).abs() < 1e-12, "{s:?}");
            assert!((s[3] - half).abs() < 1e-12, "{s:?}");
        }
        // In rows of a model, two at a time, with a row left over.
        let mut rows = |feeds: Feeds| -> Result<Vec<f64>, String> {
            let lasts: Vec<u32> = match feeds {
                Feeds::Windows(w) => w.iter().map(|(w, _)| *w.last().unwrap()).collect(),
                Feeds::Next(n) => n.iter().map(|x| x.0).collect(),
                Feeds::Live(_) => unreachable!("the choices are read by every row"),
            };
            let mut out = Vec::new();
            for k in lasts {
                out.extend(next_after(Feed::Next(k, 0))?);
            }
            Ok(out)
        };
        let items: Vec<(&[u32], &[u32])> = vec![
            (&ctx, &choices[0]),
            (&ctx[1..], &choices[2]),
            (&ctx, &choices[1]),
        ];
        let mut done = 0;
        let s = row_scores(&mut rows, 2, 4, false, &items, |n| done += n).unwrap();
        assert_eq!(done, 3);
        assert!((s[0] - 2.0 * half).abs() < 1e-12, "{s:?}");
        assert!((s[1] - 5.0 * half).abs() < 1e-12, "{s:?}");
        assert!((s[2] - sixth).abs() < 1e-12, "{s:?}");
        let mut model = next_after;
        let long = [vec![1; 5]];
        assert_eq!(
            choice_scores(&mut model, true, 4, 4, &ctx, &long).unwrap(),
            [None]
        );
    }

    /// Logits that depend on every token of `held` and its place.
    fn of_all(held: &[u32]) -> Vec<f64> {
        let mix = |h: u64, &k: &u32| (h ^ u64::from(k)).wrapping_mul(0x100_0000_01b3);
        let h = held.iter().fold(0xcbf2_9ce4_8422_2325, mix);
        (0..4).map(|k| (h >> (8 * k) & 7) as f64).collect()
    }

    #[test]
    fn rows_read_a_question_once_and_keep_the_start_that_questions_share() {
        let start = [3, 1, 2, 0, 1, 3, 2];
        let ask = |rest: &[u32]| [&start[..], rest].concat();
        let questions = [
            (ask(&[1, 1]), vec![vec![2, 3], vec![3], vec![0, 1, 2]]),
            (ask(&[2]), vec![vec![2], vec![2, 1]]),
            (ask(&[]), vec![vec![1, 0], vec![0, 0]]),
            (vec![0, 1], vec![vec![1, 2, 3, 0], vec![2]]),
            (ask(&[1, 1, 3]), vec![vec![2, 2], vec![3, 3]]),
        ];
        let items: Vec<(&[u32], &[u32])> = (questions.iter())
            .flat_map(|(q, choices)| choices.iter().map(|c| (&q[..], &c[..])))
            .collect();
        for rows in [1, 2, 3, 8] {
            let mut held: Vec<Vec<u32>> = vec![Vec::new(); rows];
            let mut read = 0;
            let mut model = |feeds: Feeds| -> Result<Vec<f64>, String> {
                match feeds {
                    Feeds::Windows(w) => {
                        for (held, &(w, from)) in held.iter_mut().zip(w) {
                            assert!(from < w.len() && held.get(..from) == Some(&w[..from]));
                            *held = w.to_vec();
                            read += w.len() - from;
                        }
                    }
                    Feeds::Next(n) => {
                        for (held, &(token, at)) in held.iter_mut().zip(n) {
                            held.truncate(at);
                            assert_eq!(held.len(), at);
                            held.push(token);
                        }
                    }
                    Feeds::Live(_) => unreachable!("the choices are read by every row"),
                }
                Ok(held.iter().flat_map(|h| of_all(h)).collect())
            };
            let mut done = 0;
            let got = row_scores(&mut model, rows, 4, false, &items, |n| done += n).unwrap();
            assert_eq!(done, items.len());
            for (&(w, c), got) in items.iter().zip(got) {
                let mut tokens = w.to_vec();
                let mut want = 0.0;
                for &k in c {
                    want += log_prob(&of_all(&tokens), 4, k);
                    tokens.push(k);
                }
                assert_eq!(got, want, "{w:?} {c:?} in {rows} rows");
            }
            if rows == 1 {
                // The whole of the first question of each start and of the
                // others what is new, or their last token.
                let every: usize = items.iter().map(|i| i.0.len()).sum();
                assert!(read * 2 < every, "read {read} of {every}");
            }
        }
    }

    #[test]
    fn rows_with_sliding_windows_go_back_only_as_far_as_they_can() {
        // Questions that share 10 tokens and go on for 40 or 90 more.
        let start: Vec<u32> = (0..10).map(|k| k % 4).collect();
        let ask = |by: u32, n: u32| {
            [&start[..], &(0..n).map(|k| k * by % 4).collect::<Vec<_>>()].concat()
        };
        let questions = [ask(1, 40), ask(2, 41), ask(3, 90), ask(1, 91), ask(1, 92)];
        // The longest choice that fits, and short ones.
        let choices = [vec![1; 65], vec![2, 3], vec![3; 65]];
        let items: Vec<(&[u32], &[u32])> = (questions.iter())
            .flat_map(|q| choices.iter().map(|c| (&q[..], &c[..])))
            .collect();
        for rows in [1, 2, 8] {
            let mut held: Vec<(Vec<u32>, usize)> = vec![(Vec::new(), 0); rows];
            let mut kept = 0;
            let mut model = |feeds: Feeds| -> Result<Vec<f64>, String> {
                match feeds {
                    Feeds::Windows(w) => {
                        for ((held, top), &(w, from)) in held.iter_mut().zip(w) {
                            assert!(from == 0 || Kv::goes_back(*top, from), "{top} to {from}");
                            assert_eq!(held.get(..from), Some(&w[..from]));
                            *top = w.len().max(if from == 0 { 0 } else { *top });
                            *held = w.to_vec();
                            kept += from;
                        }
                    }
                    Feeds::Next(n) => {
                        for ((held, top), &(token, at)) in held.iter_mut().zip(n) {
                            assert!(at == 0 || Kv::goes_back(*top, at), "{top} to {at}");
                            held.truncate(at);
                            assert_eq!(held.len(), at);
                            held.push(token);
                            *top = (*top).max(at + 1);
                        }
                    }
                    Feeds::Live(_) => unreachable!("the choices are read by every row"),
                }
                Ok(held.iter().flat_map(|h| of_all(&h.0)).collect())
            };
            let got = row_scores(&mut model, rows, 4, true, &items, |_| ()).unwrap();
            for (&(w, c), got) in items.iter().zip(got) {
                let mut tokens = w.to_vec();
                let mut want = 0.0;
                for &k in c {
                    want += log_prob(&of_all(&tokens), 4, k);
                    tokens.push(k);
                }
                assert_eq!(got, want, "{} tokens and {c:?} in {rows} rows", w.len());
            }
            // Only the last question is near enough to the end of the one
            // before it, which it repeats.
            assert!(rows > 1 || kept == 101, "kept {kept}");
        }
    }
}
