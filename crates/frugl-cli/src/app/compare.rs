//! What a run changed: the answers of the model to the questions kept
//! aside, before the training and after it, and how many are right if they
//! can be right or wrong.

use super::run::BATCH_TOKENS;
use frugl_train::json::{Json, quote};
use frugl_train::{Message, Role, Template, Tokenizer, Trainer};
use std::collections::HashMap;
use std::path::Path;

/// The questions to ask, with the right answer of each, and the answers.
pub const QUESTIONS: &str = "test.jsonl";
pub const BEFORE: &str = "before.jsonl";
pub const AFTER: &str = "after.jsonl";

/// How many questions are asked if the answers have no score.
const SHOWN: usize = 5;

/// The fewest questions that give a score. One answer of fewer would move
/// it by more than a tenth.
const FEWEST: usize = 10;

/// The most questions to a model that answers one after another, where
/// others answer 16 at once.
const IN_TURN: usize = 16;

/// The most characters of an answer that is compared with the right one.
const LABEL: usize = 40;

pub struct Compare {
    pub rows: Vec<Row>,
    pub score: Option<Score>,
    /// Whether the answers could have a score if there were more of them.
    pub few: bool,
}

pub struct Row {
    pub question: String,
    pub right: String,
    pub before: String,
    pub after: String,
}

/// How many answers are right.
#[derive(Debug, PartialEq)]
pub struct Score {
    pub before: usize,
    pub after: usize,
    /// The most common answer of the examples, and how many it gets right.
    /// A model that learned only this one learned nothing.
    pub common: String,
    pub always: usize,
}

/// The examples in the file `name` of a run, as JSON and as messages.
fn chats(dir: &Path, name: &str) -> Result<Vec<(Json, Vec<Message>)>, String> {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).map_err(|e| crate::file_error(&path, &e))?;
    let chats = frugl_train::parse_chats(text.as_bytes())?;
    (text.lines().zip(chats))
        .map(|(line, c)| Ok((Json::parse(line.as_bytes())?, c.messages)))
        .collect()
}

/// What the user asks, with the chat before it.
fn question(messages: &[Message]) -> String {
    let chat = messages.iter().filter(|m| m.role != Role::System);
    let chat: Vec<&str> = chat.map(|m| m.content.as_str()).collect();
    chat.join("\n")
}

fn answer(messages: &[Message]) -> &str {
    messages.last().map_or("", |m| &m.content)
}

/// Whether `answers` are a few short ones that come again and again, such
/// as the kinds of a request. Then an answer is right or wrong.
fn are_labels(answers: &[&str]) -> bool {
    let mut kinds: Vec<String> = answers.iter().map(|a| plain(a)).collect();
    kinds.sort();
    kinds.dedup();
    let short = |a: &str| a.chars().count() <= LABEL && !a.trim().contains('\n');
    kinds.len() * 4 <= answers.len() && answers.iter().all(|a| short(a))
}

/// An answer without what does not make it wrong: capitals, the spaces
/// around it and a period at its end.
fn plain(answer: &str) -> String {
    let answer = answer.trim();
    let answer = answer.strip_suffix('.').unwrap_or(answer);
    answer.to_lowercase()
}

/// Writes the questions to ask the model of the run in `dir`: all that were
/// kept aside if the answers can have a score, or else the first few. Gives
/// the most tokens of an answer, or nothing if there is no question that
/// `frugl sample` can ask.
pub fn write_questions(dir: &Path) -> Result<Option<usize>, String> {
    let tk_path = dir.join("tokenizer.json");
    let tk = Tokenizer::read(&tk_path)?;
    let template = Template::find(&tk_path, &tk)?;
    let (train, kept) = (chats(dir, "train.jsonl")?, chats(dir, "val.jsonl")?);
    let answers: Vec<&str> = train.iter().chain(&kept).map(|c| answer(&c.1)).collect();
    let labels = are_labels(&answers);
    let most = match (labels, in_turn(dir)?) {
        (false, _) => SHOWN,
        (true, true) => IN_TURN,
        (true, false) => kept.len(),
    };
    let (mut lines, mut longest) = (Vec::new(), 0);
    for (json, messages) in &kept {
        if lines.len() == most {
            break;
        }
        let (right, asked) = messages.split_last().ok_or("an example without messages")?;
        // It asks without tools, and a long question leaves no room for
        // the answer.
        if json.get("tools").is_some() || asked.last().map(|m| m.role) != Some(Role::User) {
            continue;
        }
        let answer = tk.encoder().encode(&right.content)?.len();
        let question = template.tokens(&tk, asked, &[], true)?.0.len();
        if question + answer >= BATCH_TOKENS {
            continue;
        }
        longest = longest.max(answer);
        let Some(Json::Arr(list)) = json.get("messages") else {
            return Err("an example without messages".into());
        };
        let asked: Vec<String> = list[..asked.len()].iter().map(Json::tojson).collect();
        lines.push(format!(
            r#"{{"messages": [{}], "right": {}}}"#,
            asked.join(", "),
            quote(&right.content)
        ));
    }
    if lines.is_empty() {
        return Ok(None);
    }
    let path = dir.join(QUESTIONS);
    std::fs::write(&path, lines.join("\n") + "\n").map_err(|e| crate::file_error(&path, &e))?;
    // Room to see an answer that goes on for too long.
    Ok(Some((longest * 3 / 2 + 8).clamp(32, 256)))
}

/// Whether the model of the run in `dir` answers one question after
/// another.
fn in_turn(dir: &Path) -> Result<bool, String> {
    let path = dir.join("model.frugl");
    let src = std::fs::read_to_string(&path).map_err(|e| crate::file_error(&path, &e))?;
    let name = path.display().to_string();
    let module =
        frugl_front::compile(&src).map_err(|e| frugl_front::render_all(&e, &name, &src))?;
    Ok(Trainer::for_model(&module, dir, None)?.one_row())
}

impl Compare {
    /// Reads the questions and the answers in the folder of a run.
    pub fn read(dir: &Path) -> Result<Compare, String> {
        let path = dir.join(QUESTIONS);
        let text = std::fs::read_to_string(&path).map_err(|e| crate::file_error(&path, &e))?;
        let (before, after) = (replies(dir, BEFORE)?, replies(dir, AFTER)?);
        let asked = frugl_train::parse_prompts(text.as_bytes())?;
        if asked.len() != before.len() || asked.len() != after.len() {
            return Err("not every question has its answers".into());
        }
        let rows: Vec<Row> = (text.lines().zip(asked))
            .zip(before.into_iter().zip(after))
            .map(|((line, p), (before, after))| {
                let right = Json::parse(line.as_bytes())?;
                let right = right.get("right").and_then(Json::as_str);
                Ok(Row {
                    question: question(&p.messages),
                    right: right.ok_or("a question without its answer")?.to_string(),
                    before,
                    after,
                })
            })
            .collect::<Result<_, String>>()?;
        let (train, kept) = (chats(dir, "train.jsonl")?, chats(dir, "val.jsonl")?);
        let train: Vec<&str> = train.iter().map(|c| answer(&c.1)).collect();
        let all: Vec<&str> = (train.iter().copied())
            .chain(kept.iter().map(|c| answer(&c.1)))
            .collect();
        let labels = are_labels(&all);
        Ok(Compare {
            score: (labels && rows.len() >= FEWEST).then(|| Score::of(&rows, &train)),
            few: labels && rows.len() < FEWEST,
            rows,
        })
    }

    /// The questions and answers as the page reads them.
    pub fn json(&self) -> String {
        let rows: Vec<String> = (self.rows.iter())
            .map(|r| {
                let right = |a: &str| match self.score {
                    Some(_) => (plain(a) == plain(&r.right)).to_string(),
                    None => "null".into(),
                };
                format!(
                    r#"{{"question":{},"right":{},"before":{},"after":{},"beforeRight":{},"afterRight":{}}}"#,
                    quote(&r.question),
                    quote(&r.right),
                    quote(&r.before),
                    quote(&r.after),
                    right(&r.before),
                    right(&r.after)
                )
            })
            .collect();
        let score = self.score.as_ref().map_or("null".into(), |s| {
            format!(
                r#"{{"before":{},"after":{},"of":{},"common":{},"always":{}}}"#,
                s.before,
                s.after,
                self.rows.len(),
                quote(&s.common),
                s.always
            )
        });
        format!(
            r#"{{"score":{score},"few":{},"rows":[{}]}}"#,
            self.few,
            rows.join(",")
        )
    }
}

impl Score {
    fn of(rows: &[Row], train: &[&str]) -> Score {
        let count = |answer: &dyn Fn(&Row) -> String| {
            rows.iter().filter(|r| answer(r) == plain(&r.right)).count()
        };
        let mut times: HashMap<String, usize> = HashMap::new();
        for a in train {
            *times.entry(plain(a)).or_default() += 1;
        }
        // The first one of those that come as often, so that it is always
        // the same one.
        let most = times.values().copied().max().unwrap_or(0);
        let common = train.iter().find(|a| times[&plain(a)] == most);
        let common = common.map_or("", |a| a.trim());
        Score {
            before: count(&|r| plain(&r.before)),
            after: count(&|r| plain(&r.after)),
            always: count(&|_| plain(common)),
            common: common.to_string(),
        }
    }
}

/// The replies that `frugl sample --prompts` wrote to the file `name`. One
/// that was cut off ends in three dots.
fn replies(dir: &Path, name: &str) -> Result<Vec<String>, String> {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).map_err(|e| crate::file_error(&path, &e))?;
    (text.lines())
        .map(|line| {
            let reply = Json::parse(line.as_bytes())?;
            let text = |name| reply.get(name).and_then(Json::as_str);
            let end = match text("end") {
                Some("length") => " ...",
                _ => "",
            };
            let words = text("text").ok_or_else(|| format!("{name}: a line without `text`"))?;
            Ok(format!("{}{end}", words.trim()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_answers_that_repeat_are_labels() {
        assert!(are_labels(&[
            "yes", "No", "no.", "Yes", "yes", "no", "no", "no"
        ]));
        // Most come once.
        assert!(!are_labels(&["a", "b", "c", "d", "a", "b"]));
        let long = "x".repeat(LABEL + 1);
        assert!(!are_labels(&[long.as_str(); 20]));
        assert!(!are_labels(&["two\nlines"; 20]));
    }

    /// A run with `n` questions whose right answer is "b" for each third
    /// one and "a" for the others. The model said "a" before and the right
    /// one after, but for the last, which was cut off.
    fn compare(n: usize) -> Compare {
        let dir =
            std::env::temp_dir().join(format!("frugl-app-compare-{n}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let right = |i: usize| if i.is_multiple_of(3) { "b" } else { "a" };
        let file = |name: &str, line: &dyn Fn(usize) -> String| {
            let lines: String = (0..n).map(|i| line(i) + "\n").collect();
            std::fs::write(dir.join(name), lines).unwrap();
        };
        for name in ["train.jsonl", "val.jsonl"] {
            file(name, &|i| {
                format!(
                    r#"{{"messages": [{{"role": "user", "content": "q{i}"}}, {{"role": "assistant", "content": "{}"}}]}}"#,
                    right(i)
                )
            });
        }
        file(QUESTIONS, &|i| {
            format!(
                r#"{{"messages": [{{"role": "system", "content": "s"}}, {{"role": "user", "content": "q{i}"}}], "right": "{}"}}"#,
                right(i)
            )
        });
        file(BEFORE, &|_| {
            r#"{"line":1,"end":"stop","text":" A.\n"}"#.into()
        });
        file(AFTER, &|i| {
            let end = if i + 1 == n { "length" } else { "stop" };
            format!(r#"{{"line":1,"end":"{end}","text":"{}"}}"#, right(i))
        });
        let compare = Compare::read(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        compare
    }

    #[test]
    fn counts_the_right_answers() {
        let c = compare(12);
        let score = Score {
            before: 8,
            after: 11,
            common: "a".into(),
            always: 8,
        };
        assert_eq!(c.score, Some(score));
        assert_eq!(c.rows[0].question, "q0");
        assert_eq!(
            (c.rows[0].before.as_str(), c.rows[11].after.as_str()),
            ("A.", "a ...")
        );
        let json = Json::parse(c.json().as_bytes()).unwrap();
        assert_eq!(
            json.get("score").and_then(|s| s.get("of")?.as_u64()),
            Some(12)
        );
        assert!(
            c.json()
                .contains(r#""beforeRight":false,"afterRight":true"#)
        );
    }

    /// A score of a few answers says little, so there is none.
    #[test]
    fn a_few_answers_have_no_score() {
        let c = compare(FEWEST - 1);
        assert!(c.score.is_none() && c.few);
        assert!(c.json().contains(r#""beforeRight":null"#));
    }
}
