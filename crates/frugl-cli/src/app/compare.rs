//! What a run changed: the answers of the model to the questions kept
//! aside, before the training and after it, and how many are right if they
//! can be right or wrong.

use crate::right::{are_labels, most_common, plain, question, reply_tokens, shown};
use crate::tune::BATCH_TOKENS;
use frugl_train::json::{Json, quote};
use frugl_train::{Message, Role, Tokenizer, Told, Trainer, last_learned};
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

pub struct Compare {
    pub rows: Vec<Row>,
    pub score: Option<Score>,
    /// Whether the answers could have a score if there were more of them.
    pub few: bool,
    /// The answers that are in the examples and that no question asked for, if the answers
    /// can have a score.
    pub untested: Vec<String>,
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

/// The last answer of an example that the model learns.
fn answer(messages: &[Message]) -> &str {
    last_learned(messages).map_or("", |(m, _)| &m.content)
}

/// Writes the questions to ask the model of the run in `dir`: all that were
/// kept aside if the answers can have a score, or else the first few. Gives
/// the most tokens of an answer, or nothing if there is no question that
/// `frugl sample` can ask.
pub fn write_questions(dir: &Path) -> Result<Option<usize>, String> {
    let tk_path = frugl_train::names::model_file(dir, "tokenizer.json");
    let tk = Tokenizer::read(&tk_path)?;
    let template = Told::find(&tk_path, &tk)?;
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
        let (right, asked) = last_learned(messages).ok_or("an example without an answer")?;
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
    Ok(Some(reply_tokens(longest)))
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
        let mut untested: Vec<String> = Vec::new();
        for a in train.iter().filter(|_| labels) {
            let same = |b: &str| plain(a) == plain(b);
            if !rows.iter().any(|r| same(&r.right)) && !untested.iter().any(|u| same(u)) {
                untested.push(a.to_string());
            }
        }
        Ok(Compare {
            untested,
            score: (labels && rows.len() >= FEWEST).then(|| Score::of(&rows, &train)),
            few: labels && rows.len() < FEWEST,
            rows,
        })
    }

    /// The questions and answers as the page reads them.
    pub fn json(&self) -> String {
        let rows: Vec<String> = (self.rows.iter())
            .map(|r| {
                let right = |a: &str| match self.score.is_some() || self.few {
                    true => (plain(a) == plain(&r.right)).to_string(),
                    false => "null".into(),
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
            r#"{{"score":{score},"few":{},"untested":{},"rows":[{}]}}"#,
            self.few,
            super::list_json(&self.untested),
            rows.join(",")
        )
    }
}

impl Score {
    fn of(rows: &[Row], train: &[&str]) -> Score {
        let count = |answer: &dyn Fn(&Row) -> String| {
            rows.iter().filter(|r| answer(r) == plain(&r.right)).count()
        };
        let common = most_common(train, plain).map_or("", |c| c.0);
        Score {
            before: count(&|r| plain(&r.before)),
            after: count(&|r| plain(&r.after)),
            always: count(&|_| plain(common)),
            common: common.to_string(),
        }
    }
}

/// The replies that `frugl sample --prompts` wrote to the file `name`.
fn replies(dir: &Path, name: &str) -> Result<Vec<String>, String> {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).map_err(|e| crate::file_error(&path, &e))?;
    (text.lines())
        .map(|line| {
            let reply = Json::parse(line.as_bytes())?;
            let text = |name| reply.get(name).and_then(Json::as_str);
            let words = text("text").ok_or_else(|| format!("{name}: a line without `text`"))?;
            Ok(shown(words, text("end") == Some("length")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(c.untested.is_empty() && c.json().contains(r#""few":true"#));
    }

    /// `frugl sample` asks without tools, so an example that needs them is
    /// no question.
    #[test]
    fn a_question_with_tools_is_not_asked() {
        let dir = std::env::temp_dir().join(format!("frugl-app-tools-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        // Every byte that can be a letter of the template or of a question.
        let letters = (b'!'..=b'~').map(char::from).chain(['Ġ', 'Ċ']);
        let vocab: Vec<String> = (letters.enumerate())
            .map(|(i, c)| format!("{}: {i}", quote(&c.to_string())))
            .collect();
        let added: Vec<String> = (["<|endoftext|>", "<|im_start|>", "<|im_end|>"].iter())
            .zip(vocab.len()..)
            .map(|(t, i)| format!(r#"{{"id": {i}, "content": "{t}", "special": true}}"#))
            .collect();
        write(
            "tokenizer.json",
            &format!(
                r#"{{"added_tokens": [{}], "decoder": {{"type": "ByteLevel"}},
                    "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
                    "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}}}"#,
                added.join(", "),
                vocab.join(", ")
            ),
        );
        write(
            "tokenizer_config.json",
            r#"{"chat_template": "{% for m in messages %}{% if loop.first and m['role'] != 'system' %}{{ '<|im_start|>system\nBe brief.<|im_end|>\n' }}{% endif %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"}"#,
        );
        write(
            "model.frugl",
            r#"model M { param w: f32[99, 99] = zeros; }
               optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
               train run {
                 model M;
                 data d = tokens("train.jsonl", 1, 8);
                 loss mean(cross_entropy(model.w[batch.idx], batch.tgt));
                 optimizer SGD(lr = 0.1);
               }"#,
        );
        let chat = |q: &str, tools: &str| {
            format!(
                r#"{{"messages": [{{"role": "user", "content": "{q}"}}, {{"role": "assistant", "content": "a"}}]{tools}}}"#
            ) + "\n"
        };
        let tools = r#", "tools": [{"type": "function", "function": {"name": "f"}}]"#;
        write("train.jsonl", &chat("q", ""));
        write("val.jsonl", &(chat("q", tools) + &chat("qq", "")));
        assert!(write_questions(&dir).unwrap().is_some());
        assert_eq!(
            std::fs::read_to_string(dir.join(QUESTIONS)).unwrap(),
            "{\"messages\": [{\"role\": \"user\", \"content\": \"qq\"}], \"right\": \"a\"}\n"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
