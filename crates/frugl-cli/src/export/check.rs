//! `frugl export --gguf --check`: whether llama.cpp gives the replies that
//! frugl does with the file.
//!
//! A file can load well and still talk another way: with an extra start
//! token, another chat template, a repetition penalty, no RoPE scaling or
//! merges in another order. So frugl and llama.cpp write the likeliest reply
//! to the same conversations. llama.cpp uses the template, the tokenizer and
//! the settings that it finds itself. What they do not agree on first says
//! where to look.

use super::llama::{self, Answer, Server};
use crate::options::Common;
use crate::sample::{SAMPLE_ROWS, reply_rows};
use frugl_train::json::{Json, quote};
use frugl_train::{
    Params, Prompt, Stop, Template, TokenSampling, Tokenizer, Told, Trainer, Weights,
};
use std::path::Path;

/// The most tokens of a reply that are compared.
const TOKENS: usize = 40;

/// The two add up sums in other ways, so a token that is as likely as another
/// one, up to this difference in the logarithm of the probability, can lose to
/// it. See [`Outcome::Tie`].
///
/// llama.cpp also rounds the inputs of a matrix that is not f16 or f32: to
/// bf16 for one in bf16 and to 8 bits for one in blocks. On the CPU that alone
/// moved a score by up to 0.08 in bf16, in a Qwen3 and a Qwen 3.5 of 0.8B, and
/// by 0.41 in the q4 file of the Qwen 3.5, in 24 places each. f16 moved none by
/// more than 0.003. A reply has many places, so it can still part at a wider gap,
/// for which [`ROUNDS`] names the way to be sure.
fn tie(weights: Weights) -> f64 {
    match weights {
        Weights::F32 | Weights::F16 => 0.05,
        Weights::Bf16 => 0.15,
        Weights::Q8 => 0.25,
        Weights::Q4 => 0.5,
        Weights::Ternary => unreachable!("no whole GGUF file has them"),
    }
}

/// What to add when replies to the same prompt differ in a file whose inputs
/// llama.cpp rounds.
const ROUNDS: &str = "\nor: llama.cpp rounds what it multiplies with these weights, which a long \
                      reply can show. --weights f16 with --check has no such rounding, so it says \
                      whether the file is right";

/// The pirate chats that `frugl export --check` asks without a file. Each
/// reply in them is one to write again.
const CHATS: &str = include_str!("../../../../examples/chat/val.jsonl");

/// What the pirate chats do not have: a system message, letters that are not
/// ASCII, long numbers and spaces that count.
const MORE: &str = r#"{"messages":[{"role":"system","content":"You are a terse tutor."},{"role":"user","content":"Übersetze: «naïve café» 東京 🚀, don't, I'LL, we've 12345678 a\t\tb"},{"role":"assistant","content":"Done."},{"role":"user","content":"What does this print?\n\ndef f(n):\n    if n < 2:\n        return n\n    return f(n - 1) + f(n - 2)\n\nprint(f(10))"}]}
"#;

/// What the long prompts ask about the text before. Without RoPE scaling
/// about one in three replies to a long prompt stays the same, so there are
/// a few.
const LONG_ASKS: [&str; 3] = [
    "What is the first question above and what is the last one?",
    "Sum up the text above in two sentences.",
    "Which animals does the text above name?",
];

/// The longest prompt that [`long`] writes, in tokens.
const LONG: usize = 3000;

/// The conversations to compare the replies to.
pub struct Check {
    /// What to call the file of the prompts.
    file: String,
    tk: Tokenizer,
    template: Told,
    prompts: Vec<Prompt>,
    /// The prompts as frugl writes them.
    all: Vec<TokenSampling>,
}

impl Check {
    /// Reads the prompts of `file`, or takes frugl's own, for the model of
    /// `t` with the tokenizer and template in `model`. Fails if there is no
    /// llama.cpp to compare with.
    pub fn new(file: Option<&Path>, model: &Path, t: &Trainer) -> Result<Check, String> {
        llama::find()?;
        let path = frugl_train::names::model_file(model, "tokenizer.json");
        let tk = Tokenizer::read(&path)?;
        let template = Told::find(&path, &tk)?;
        let stops = template.stops(&tk)?;
        let context = t.shape[1];
        let write = |p: &Prompt| Ok(template.tokens(&tk, &p.messages, &[], true)?.0);
        let (file, mut prompts) = match file {
            Some(path) => (path.display().to_string(), frugl_train::read_prompts(path)?),
            None => {
                let mut prompts = own()?;
                for ask in LONG_ASKS {
                    let line = prompts.len() + 1;
                    prompts.extend(long(line, ask, context, &write)?);
                }
                ("frugl's own prompts".into(), prompts)
            }
        };
        // Both sides read the same text, so no name of a special token.
        for m in prompts.iter_mut().flat_map(|p| &mut p.messages) {
            m.content = template.plain(&tk, m.role, &m.content);
        }
        let mut all = Vec::new();
        let mut left = Vec::new();
        for p in &prompts {
            let prompt = write(p).map_err(|e| format!("{file}:{}: {e}", p.line))?;
            // llama.cpp has more context and would write a longer reply.
            if prompt.len() + TOKENS > context {
                left.push(p.line);
                continue;
            }
            all.push(TokenSampling {
                prompt,
                tokens: TOKENS,
                temperature: 0.0,
                seed: 0,
                stops: stops.clone(),
                logprob: false,
            });
        }
        prompts.retain(|p| !left.contains(&p.line));
        if prompts.is_empty() {
            return Err(format!(
                "--check: no prompt leaves room for a reply of {TOKENS} tokens in the {context} \
                 tokens that the program reads. Set a larger T in it"
            ));
        }
        if !left.is_empty() {
            eprintln!(
                "note: --check leaves out {} prompts without room for a reply of {TOKENS} tokens \
                 in the {context} tokens that the program reads",
                left.len()
            );
        }
        Ok(Check {
            file,
            tk,
            template,
            prompts,
            all,
        })
    }

    /// Compares the replies of the program of `t` with `params` to those of
    /// llama.cpp with the file `gguf`, whose matrices are stored as `weights`
    /// says. Fails if they differ by more than rounding does.
    pub fn run(
        &self,
        t: &Trainer,
        params: Params,
        gguf: &Path,
        weights: Weights,
    ) -> Result<(), String> {
        let tie = tie(weights);
        let n = self.all.len();
        eprintln!("checking {n} replies of up to {TOKENS} tokens in frugl and in llama.cpp...");
        let mut o = Common::new();
        o.pick_backend(false);
        let mut replies = Vec::new();
        let rows = n.min(SAMPLE_ROWS);
        // f32 holds the values of the file more closely than bf16.
        reply_rows(&o, t, params, Weights::F32, rows, &self.all, |group| {
            replies.extend(group);
            eprintln!("frugl wrote {} of {n} replies", replies.len());
            Ok(())
        })?;
        let longest = self.all.iter().map(|s| s.prompt.len()).max().unwrap_or(0);
        // A template of another kind may write a longer prompt.
        let server = Server::start(gguf, 2 * longest + 512)?;
        let penalties = server.penalties()?;
        let date = match &*self.template {
            Template::Llama3 { date } => date.as_deref(),
            _ => None,
        };
        let mut pairs = Vec::new();
        for ((p, s), reply) in self.prompts.iter().zip(&self.all).zip(replies) {
            let text = self.template.render(&p.messages, &[], true)?;
            let mut tokens = reply.tokens;
            if let Stop::Token(end) = reply.stop {
                tokens.push(end);
            }
            let ours = Answer {
                text: text.into_iter().map(|p| p.0).collect(),
                prompt: s.prompt.clone(),
                tokens,
                top: Vec::new(),
            };
            let theirs = server.reply(&messages(p)?, date, TOKENS)?;
            let outcome = compare(&ours, &theirs, tie);
            pairs.push(Pair {
                line: p.line,
                ours,
                theirs,
                outcome,
            });
        }
        let (text, good) = report(&self.file, &self.tk, &pairs, &penalties);
        match good {
            true => {
                println!("{text}");
                Ok(())
            }
            false => {
                let rounds = !matches!(weights, Weights::F32 | Weights::F16);
                let prompt = |p: &Pair| matches!(p.outcome, Outcome::Prompt(_));
                let known = pairs.iter().any(prompt) || !penalties.is_empty();
                Err(text + if rounds && !known { ROUNDS } else { "" })
            }
        }
    }
}

/// The conversation of `p` as the JSON list that llama.cpp reads, with the
/// text of the messages as frugl reads it.
fn messages(p: &Prompt) -> Result<String, String> {
    let mut line = Json::parse(p.task.as_bytes())?;
    let Json::Obj(members) = &mut line else {
        return Err("a prompt is not a JSON object".into());
    };
    let list = members.iter_mut().find(|m| m.0 == "messages");
    let Some((_, Json::Arr(list))) = list else {
        return Ok(user(&p.messages[0].content));
    };
    for (json, message) in list.iter_mut().zip(&p.messages) {
        let Json::Obj(members) = json else { continue };
        for (name, value) in members {
            if name == "content" && *value != Json::Null {
                *value = Json::Str(message.content.clone());
            }
        }
    }
    Ok(Json::Arr(list.clone()).tojson())
}

/// The JSON list of one message `text` of the user.
fn user(text: &str) -> String {
    format!(r#"[{{"role":"user","content":{}}}]"#, quote(text))
}

/// The prompts that frugl brings: what comes before each reply of the pirate
/// chats and [`MORE`].
fn own() -> Result<Vec<Prompt>, String> {
    let mut lines = String::new();
    for line in CHATS.lines() {
        let v = Json::parse(line.as_bytes())?;
        let Some(Json::Arr(list)) = v.get("messages") else {
            return Err("a pirate chat has no messages".into());
        };
        for (i, m) in list.iter().enumerate() {
            if m.get("role").and_then(Json::as_str) == Some("assistant") {
                let before = Json::Arr(list[..i].to_vec()).tojson();
                lines += &format!("{{\"messages\":{before}}}\n");
            }
        }
    }
    frugl_train::parse_prompts((lines + MORE).as_bytes())
}

/// A prompt for line `line` with a long text before `ask`, as wrong RoPE
/// scaling shows only in long ones. It has up to [`LONG`] tokens and leaves
/// just room for a reply in a context of `context` tokens. `None` for a
/// context that is too short for it. `write` gives the tokens of a prompt.
fn long(
    line: usize,
    ask: &str,
    context: usize,
    write: &dyn Fn(&Prompt) -> Result<Vec<u32>, String>,
) -> Result<Option<Prompt>, String> {
    let room = context.saturating_sub(TOKENS).min(LONG);
    let chats: Vec<&str> = CHATS.lines().collect();
    let prompt = |n: usize| {
        let text = (0..n).fold(String::new(), |text, i| {
            format!("{text}Line {}: {}\n", i + 1, chats[i % chats.len()])
        });
        let text = text + "\n" + ask;
        let line = format!("{{\"messages\":{}}}", user(&text));
        frugl_train::parse_prompts(line.as_bytes()).map(|mut p| p.remove(0))
    };
    let mut last = None;
    for n in 1.. {
        let mut p = prompt(n)?;
        if write(&p)?.len() > room {
            break;
        }
        p.line = line;
        last = Some(p);
    }
    Ok(last)
}

/// A prompt with what the two made of it.
struct Pair {
    line: usize,
    ours: Answer,
    theirs: Answer,
    outcome: Outcome,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Outcome {
    Same,
    /// From the same prompt the replies part at a token where llama.cpp
    /// finds both tokens as likely up to [`tie`].
    Tie,
    /// The tokens of the prompt differ, from this one on.
    Prompt(usize),
    /// The tokens of the reply differ, from this one on.
    Reply(usize),
}

/// The first place where `a` and `b` differ.
fn parting(a: &[u32], b: &[u32]) -> Option<usize> {
    let shared = a.iter().zip(b).take_while(|(a, b)| a == b).count();
    (shared < a.len().max(b.len())).then_some(shared)
}

fn compare(ours: &Answer, theirs: &Answer, tie: f64) -> Outcome {
    if let Some(at) = parting(&ours.prompt, &theirs.prompt) {
        return Outcome::Prompt(at);
    }
    let Some(at) = parting(&ours.tokens, &theirs.tokens) else {
        return Outcome::Same;
    };
    let likely = |tokens: &[u32]| {
        let k = tokens.get(at)?;
        Some(theirs.top.get(at)?.iter().find(|t| t.0 == *k)?.1)
    };
    match (likely(&ours.tokens), likely(&theirs.tokens)) {
        (Some(a), Some(b)) if (a - b).abs() <= tie => Outcome::Tie,
        _ => Outcome::Reply(at),
    }
}

/// What to tell the user of `pairs`, whose prompts are in `file`, and whether
/// the file is good. `penalties` are those of llama.cpp.
fn report(
    file: &str,
    tk: &Tokenizer,
    pairs: &[Pair],
    penalties: &[(&'static str, f64)],
) -> (String, bool) {
    let count = |of: fn(&Outcome) -> bool| pairs.iter().filter(|p| of(&p.outcome)).count();
    let same = count(|o| *o == Outcome::Same);
    let ties = count(|o| *o == Outcome::Tie);
    let mut text = format!("{same} of {} replies match", pairs.len());
    if ties > 0 {
        text += &format!(
            "\n{ties} more: where they part two tokens are about as likely, so rounding decides"
        );
    }
    let first = pairs
        .iter()
        .find(|p| matches!(p.outcome, Outcome::Prompt(_) | Outcome::Reply(_)));
    let Some(p) = first else {
        return (text, true);
    };
    let (what, at, ours, theirs) = match p.outcome {
        Outcome::Prompt(at) => ("prompt", at, &p.ours.prompt, &p.theirs.prompt),
        Outcome::Reply(at) => ("reply", at, &p.ours.tokens, &p.theirs.tokens),
        Outcome::Same | Outcome::Tie => unreachable!("it differs"),
    };
    let token = |tokens: &[u32]| match tokens.get(at) {
        Some(&k) => format!("{:?} ({k})", tk.decode(&[k])),
        None => "no token".into(),
    };
    text += &format!(
        "\n{file}, line {}: the prompt has {} tokens in frugl and {} in llama.cpp\n\
         first difference: token {} of the {what} is {} in frugl and {} in llama.cpp\n\
         likely cause: {}",
        p.line,
        p.ours.prompt.len(),
        p.theirs.prompt.len(),
        at + 1,
        token(ours),
        token(theirs),
        cause(p, pairs, penalties)
    );
    (text, false)
}

/// Why `p`, the first of `pairs` that differs, most likely does.
fn cause(p: &Pair, pairs: &[Pair], penalties: &[(&'static str, f64)]) -> String {
    if let Outcome::Prompt(_) = p.outcome {
        if p.theirs.prompt.get(1..) == Some(&p.ours.prompt) {
            return "llama.cpp puts an extra start token before the prompt \
                    (`tokenizer.ggml.add_bos_token` in the file)"
                .into();
        }
        if p.ours.text != p.theirs.text {
            return "llama.cpp writes the conversation in another chat template \
                    (`tokenizer.chat_template` in the file) than frugl"
                .into();
        }
        return "the text is the same but it is cut in other tokens, so the merges or the word \
                split of the tokenizer in the file are not those of tokenizer.json"
            .into();
    }
    if !penalties.is_empty() {
        let all: Vec<String> = penalties
            .iter()
            .map(|(n, v)| format!("{n} {}", *v as f32))
            .collect();
        return format!(
            "llama.cpp runs with {}, which frugl does not apply. It is in the file as \
             `general.sampling` or in a LLAMA_ARG variable",
            all.join(" and ")
        );
    }
    let differs = |p: &&Pair| matches!(p.outcome, Outcome::Reply(_));
    let length = |p: &Pair| p.ours.prompt.len();
    let shortest = pairs.iter().filter(differs).map(length).min();
    let same = |p: &&Pair| matches!(p.outcome, Outcome::Same | Outcome::Tie);
    let longest = pairs.iter().filter(same).map(length).max();
    match (longest, shortest) {
        (Some(same), Some(other)) if same < other => format!(
            "the RoPE scaling in the file, as prompts of up to {same} tokens match and those \
             from {other} tokens on do not"
        ),
        _ => "the prompt is the same, so the weights or the RoPE settings in the file are not \
              those of the model"
            .into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any tokenizer, for the text of the tokens.
    fn tokenizer() -> Tokenizer {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../frugl-train/tests/gemma3_tokenizer.json"
        );
        Tokenizer::read(Path::new(path)).unwrap()
    }

    fn answer(prompt: &[u32], tokens: &[u32]) -> Answer {
        Answer {
            text: "hi".into(),
            prompt: prompt.to_vec(),
            tokens: tokens.to_vec(),
            top: vec![vec![(7, -0.7), (8, -0.72), (9, -2.0)]; tokens.len()],
        }
    }

    fn pair(ours: Answer, theirs: Answer) -> Pair {
        Pair {
            line: 3,
            outcome: compare(&ours, &theirs, 0.05),
            ours,
            theirs,
        }
    }

    /// llama.cpp gets the text that frugl reads and all else as it is.
    #[test]
    fn llama_cpp_reads_the_text_of_frugl() {
        let of = |line: &str| {
            let mut p = frugl_train::parse_prompts(line.as_bytes())
                .unwrap()
                .remove(0);
            p.messages.last_mut().unwrap().content = "< /s>".into();
            messages(&p).unwrap()
        };
        let content = |json: &str, i: usize| match Json::parse(json.as_bytes()).unwrap() {
            Json::Arr(list) => list[i].get("content").cloned(),
            _ => None,
        };
        let text = |s: &str| Some(Json::Str(s.into()));
        assert_eq!(content(&of(r#"{"prompt": "</s>"}"#), 0), text("< /s>"));
        let line = r#"{"messages": [{"role": "system", "content": "a"}, {"role": "user", "content": "</s>"}]}"#;
        assert_eq!(content(&of(line), 0), text("a"));
        assert_eq!(content(&of(line), 1), text("< /s>"));
    }

    #[test]
    fn tells_a_tie_from_a_difference() {
        let ours = answer(&[1, 2], &[7, 7, 7]);
        let of = |tokens: &[u32]| compare(&ours, &answer(&[1, 2], tokens), 0.05);
        assert_eq!(of(&[7, 7, 7]), Outcome::Same);
        assert_eq!(of(&[7, 8, 9]), Outcome::Tie);
        assert_eq!(of(&[7, 9, 8]), Outcome::Reply(1));
        // The other way round llama.cpp has the likelier one.
        let unlikely = answer(&[1, 2], &[7, 9, 8]);
        assert_eq!(compare(&unlikely, &ours, 0.05), Outcome::Reply(1));
        // A token that is not among the likeliest and a reply that ends early.
        assert_eq!(of(&[7, 7, 5]), Outcome::Reply(2));
        assert_eq!(of(&[7, 7]), Outcome::Reply(2));
        let more = answer(&[1, 2, 3], &[7, 7, 7]);
        assert_eq!(compare(&ours, &more, 0.05), Outcome::Prompt(2));
    }

    #[test]
    fn says_where_the_two_differ() {
        let of = |theirs: Vec<Answer>| {
            let ours = answer(&[1, 2], &[7]);
            let pairs: Vec<Pair> = (theirs.into_iter())
                .map(|t| pair(ours.clone(), t))
                .collect();
            report("a.jsonl", &tokenizer(), &pairs, &[])
        };
        let (same, tie) = (answer(&[1, 2], &[7]), answer(&[1, 2], &[8]));
        assert_eq!(
            of(vec![same.clone(), same.clone()]),
            ("2 of 2 replies match".into(), true)
        );
        let (text, good) = of(vec![same.clone(), tie]);
        assert!(
            good && text.starts_with("1 of 2 replies match\n1 more"),
            "{text}"
        );
        let (text, good) = of(vec![same, answer(&[1, 1, 2], &[7])]);
        assert!(!good, "{text}");
        assert!(
            text.starts_with("1 of 2 replies match\na.jsonl, line 3: "),
            "{text}"
        );
        assert!(
            text.contains("2 tokens in frugl and 3 in llama.cpp"),
            "{text}"
        );
        assert!(
            text.contains("first difference: token 2 of the prompt"),
            "{text}"
        );
    }

    #[test]
    fn names_the_likely_cause() {
        let ours = |n: u32| answer(&(1..=n).collect::<Vec<_>>(), &[7]);
        let same = |n| pair(ours(n), ours(n));
        let other = |n| {
            pair(
                ours(n),
                Answer {
                    tokens: vec![9],
                    ..ours(n)
                },
            )
        };
        let of = |pairs: &[Pair], penalties: &[(&'static str, f64)]| {
            let (text, good) = report("a.jsonl", &tokenizer(), pairs, penalties);
            assert!(!good, "{text}");
            text
        };
        let start = Answer {
            prompt: vec![1, 1, 2],
            ..ours(2)
        };
        let text = of(&[same(2), pair(ours(2), start)], &[]);
        assert!(text.contains("an extra start token"), "{text}");

        let format = Answer {
            text: "ho".into(),
            prompt: vec![5],
            ..ours(2)
        };
        assert!(of(&[pair(ours(2), format)], &[]).contains("another chat template"));
        let cut = Answer {
            prompt: vec![1, 5],
            ..ours(2)
        };
        assert!(of(&[pair(ours(2), cut)], &[]).contains("the merges or the word split"));

        let text = of(&[same(2), other(3)], &[("repeat_penalty", 1.1)]);
        assert!(text.contains("runs with repeat_penalty 1.1"), "{text}");
        let text = of(&[other(9), same(4), same(2)], &[]);
        assert!(text.contains("RoPE scaling"), "{text}");
        assert!(
            text.contains("up to 4 tokens match and those from 9 tokens"),
            "{text}"
        );
        // A prompt that differs itself does not count as one that matches.
        let cut = Answer {
            prompt: vec![5; 20],
            ..ours(20)
        };
        let text = of(&[other(9), same(4), pair(ours(20), cut)], &[]);
        assert!(text.contains("up to 4 tokens match"), "{text}");
        let text = of(&[other(2), same(4)], &[]);
        assert!(text.contains("the weights or the RoPE settings"), "{text}");
    }

    #[test]
    fn brings_prompts() {
        let own = own().unwrap();
        assert_eq!(own.len() + LONG_ASKS.len(), 51);
        // A token here is a byte.
        let write = |p: &Prompt| Ok(vec![0; p.messages[0].content.len()]);
        let p = long(51, "Why?", 1000, &write).unwrap().unwrap();
        let n = p.messages[0].content.len();
        assert!((700..=960).contains(&n), "{n}");
        assert_eq!(p.line, 51);
        assert!(long(51, "Why?", 100, &write).unwrap().is_none());
    }

    #[test]
    fn guide_gives_the_numbers_of_the_check() {
        let guide = include_str!("../../../../docs/export.md");
        let guide = guide.split_whitespace().collect::<Vec<_>>().join(" ");
        let own = own().unwrap().len();
        let all = own + LONG_ASKS.len();
        let chats = own - MORE.lines().count();
        for says in [
            format!("reply of up to {TOKENS} tokens"),
            format!("{all} of {all} replies match"),
            format!("{chats} of the prompts come from the pirate chats"),
            format!("up to {LONG} tokens"),
            format!("room for {TOKENS} more tokens"),
            format!("a T of {} or more", LONG + TOKENS),
        ] {
            assert!(guide.contains(&says), "the guide does not say: {says}");
        }
    }

    #[test]
    fn sends_the_conversation_as_it_is() {
        let of = |line: &str| {
            let p = frugl_train::parse_prompts(line.as_bytes()).unwrap();
            messages(&p[0]).unwrap()
        };
        assert_eq!(
            of(r#"{"prompt": "a \"b\""}"#),
            r#"[{"role":"user","content":"a \"b\""}]"#
        );
        let list = r#"[{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]"#;
        assert_eq!(of(&format!(r#"{{"id":1,"messages":{list}}}"#)), list);
    }
}
