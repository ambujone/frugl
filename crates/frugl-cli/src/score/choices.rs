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
use crate::options::{Common, num};
use crate::sample::{open_params, with_logits};
use crate::{file_error, hub};
use frugl_train::json::Json;
use frugl_train::{Feed, Logits, Tokenizer};
use std::io::Write;
use std::path::Path;

/// The most tokens that a model directory reads, as lm-evaluation-harness
/// reads at most 2048 by default.
const CONTEXT: usize = 2048;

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
/// lm-evaluation-harness splits them: the spaces at the end of the
/// question go to the choice, the question is encoded alone, and a choice
/// gets the tokens of the whole text after as many tokens as the question
/// has. A question without tokens is the start token.
pub fn encode(tk: &Tokenizer, q: &Question) -> Result<(Vec<u32>, Vec<Vec<u32>>), char> {
    let encoder = tk.encoder();
    let context = q.question.trim_end_matches(' ');
    let spaces = &q.question[context.len()..];
    let mut ctx = encoder.encode(context)?;
    let mut choices = Vec::with_capacity(q.choices.len());
    for c in &q.choices {
        let whole = encoder.encode(&format!("{context}{spaces} {c}"))?;
        choices.push(whole[ctx.len().min(whole.len())..].to_vec());
    }
    if ctx.is_empty() {
        ctx.push(tk.start);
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
    // state after it, as only a recurrent model does.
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

/// The index of the first highest of `scores`.
fn best(scores: impl Iterator<Item = f64>) -> usize {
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
    let text = std::fs::read_to_string(file).map_err(|e| file_error(file, &e))?;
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
    let (window, classes) = (t.shape[1], t.classes());
    let params = open_params(&t, &m.load)?;
    let mut progress = Progress::new("the model", questions.len());
    let (scored, skipped) = with_logits(&o, &t, params, weights, |logits, cache| {
        let (mut scored, mut skipped) = (Vec::new(), Vec::new());
        for (q, (ctx, choices)) in questions.iter().zip(&encoded) {
            let scores = choice_scores(logits, cache, window, classes, ctx, choices)?;
            progress.add(1);
            let Some(scores) = scores.into_iter().collect::<Option<Vec<f64>>>() else {
                skipped.push(q.line);
                continue;
            };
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
        Ok((scored, skipped))
    })?;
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
    std::fs::write(out, text).map_err(|e| file_error(out, &e))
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
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "{}: {n} questions", file.display());
    for (name, k) in [("acc", right), ("acc_norm", norm)] {
        let (p, err) = share(k, n);
        let _ = writeln!(stdout, "{name:<9} {p:.4} ± {err:.4}  ({k} of {n} right)");
    }
    let _ = writeln!(stdout, "{:<9} {chance:.4}  (a random choice)", "chance");
    if !skipped.is_empty() {
        let lines: Vec<String> = skipped.iter().map(usize::to_string).collect();
        let _ = writeln!(
            stdout,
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
        let mut model = next_after;
        let long = [vec![1; 5]];
        assert_eq!(
            choice_scores(&mut model, true, 4, 4, &ctx, &long).unwrap(),
            [None]
        );
    }
}
