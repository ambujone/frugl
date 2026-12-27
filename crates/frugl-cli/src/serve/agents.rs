//! Coding agents and SDKs against the server, with a model that writes what a
//! script says. What is tested is what the clients see and which tokens the
//! model reads, so the words of a model do not matter.

use super::*;
use frugl_train::{Feed, Predict};

/// A model that writes a script: the reply to a prompt that has the results of
/// `n` tool calls is the `n`th. It counts the tokens it reads. It is
/// recurrent with the template of Qwen 3.5, as those models are.
pub(super) struct Script {
    /// What starts and ends a reply.
    start: Vec<u32>,
    end: u32,
    width: usize,
    /// Gives the reply to the text of a prompt.
    say: Box<dyn Fn(&str) -> String>,
    tk: Tokenizer,
    recurrent: bool,
    /// The tokens it read, those that each slot saved and those of each
    /// conversation that waits.
    seen: Vec<u32>,
    saved: Vec<Vec<u32>>,
    parked: Vec<Vec<u32>>,
    /// The reply it writes after so many tokens.
    reply: (usize, Vec<u32>),
    pub read: usize,
}

impl Script {
    pub fn new(tk: Tokenizer, template: &Template, say: Box<dyn Fn(&str) -> String>) -> Script {
        Script {
            start: tk.encoder().encode(template.reply()).unwrap(),
            end: tk.added(template.end()).unwrap(),
            width: tk.len(),
            say,
            tk,
            recurrent: matches!(template, Template::Qwen3_5 { .. }),
            seen: Vec::new(),
            saved: Vec::new(),
            parked: Vec::new(),
            reply: (usize::MAX, Vec::new()),
            read: 0,
        }
    }

    /// A context of `size` tokens for it.
    pub fn context(&self, size: usize) -> Context {
        let context = Context::new(size, 512, self.width, frugl_train::Device::Cpu);
        let context = context.with_room(1 << 30);
        match self.recurrent {
            true => context.recurrent(),
            false => context,
        }
    }
}

impl Predict for Script {
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
        let (tokens, from) = match &feed {
            Feed::Next(k, pos) => (std::slice::from_ref(k), *pos),
            Feed::Window(w, from) => (&w[*from..], *from),
        };
        // The state of a recurrent model is that after the last token, so it
        // cannot go back.
        if from == 0 || !self.recurrent {
            if from < self.seen.len() {
                self.reply.0 = usize::MAX;
            }
            self.seen.truncate(from);
        }
        assert_eq!(self.seen.len(), from);
        self.seen.extend(tokens);
        self.read += tokens.len();
        if self.seen.ends_with(&self.start) {
            let reply = (self.say)(&self.tk.decode(&self.seen));
            self.reply = (self.seen.len(), self.tk.encoder().encode(&reply)?);
        }
        let mut row = vec![0.0; self.width];
        if let Some(i) = self.seen.len().checked_sub(self.reply.0) {
            let (said, reply) = (&self.seen[self.reply.0..], &self.reply.1);
            if i > 0 && reply.get(i - 1) != said.last() && i <= reply.len() {
                let kept = self.tk.decode(said);
                eprintln!("the guide kept the model from its script after {kept:?}");
            }
            let next = reply.get(i).copied().unwrap_or(self.end);
            row[next as usize] = 1000.0;
        }
        Ok(row)
    }

    fn show(&mut self, _: &[Placed]) -> Result<(), String> {
        Ok(())
    }

    fn save(&mut self, slot: usize) -> Result<bool, String> {
        if !self.recurrent {
            return Ok(false);
        }
        self.saved
            .resize(self.saved.len().max(slot + 1), Vec::new());
        self.saved[slot] = self.seen.clone();
        Ok(true)
    }

    fn parks(&self, n: usize, _: usize) -> usize {
        4 * n
    }

    fn park(&mut self, slot: usize, _: usize, n: usize, _: usize) -> Result<(), String> {
        self.parked
            .resize(self.parked.len().max(slot + 1), Vec::new());
        self.parked[slot] = self.seen[..n].to_vec();
        Ok(())
    }

    fn fetch(&mut self, slot: usize, n: usize) -> Result<(), String> {
        self.seen = self.parked[slot][..n].to_vec();
        self.reply.0 = usize::MAX;
        Ok(())
    }

    fn restore(&mut self, slot: usize) -> Result<(), String> {
        self.seen = self.saved[slot].clone();
        // The next tokens are of a prompt.
        self.reply.0 = usize::MAX;
        Ok(())
    }
}

/// The reply of the script `replies` to a prompt. One without tools asks for
/// the title of a session.
pub(super) fn scripted(replies: Vec<String>) -> Box<dyn Fn(&str) -> String> {
    Box::new(move |prompt| {
        if !prompt.contains("<tools>") {
            return "A small task".into();
        }
        // smolagents writes the results of tools itself.
        let results = ["<tool_response>", "user\nObservation:"];
        let n: usize = results.iter().map(|r| prompt.matches(r).count()).sum();
        // An agent may ask on its own, with a tool for the answer.
        let known = |reply: &&String| match reply.split_once("<function=") {
            Some((_, call)) => {
                let name = call.split('>').next().unwrap();
                prompt.contains(&format!(r#""name": "{name}""#))
            }
            None => true,
        };
        let reply = replies.get(n).filter(known);
        reply.map_or("All done.", |r| r).into()
    })
}

/// Serves the script in the JSON file `FRUGL_SCRIPT` for a client that
/// `bench/agents/run.py` starts: a list of replies.
#[test]
#[ignore = "bench/agents/run.py runs it"]
fn serves_a_script() {
    let env = |name: &str| std::env::var(name).ok();
    let script = std::fs::read(env("FRUGL_SCRIPT").unwrap()).unwrap();
    let Json::Arr(replies) = Json::parse(&script).unwrap() else {
        panic!("the script is not a list")
    };
    let replies = (replies.iter().map(|r| r.as_str().unwrap().to_string())).collect();
    let path = env("FRUGL_TOKENIZER").unwrap();
    let tk = Tokenizer::parse_json(&std::fs::read(&path).unwrap()).unwrap();
    let template = match env("FRUGL_TEMPLATE").as_deref() {
        Some("qwen3") => Template::Qwen3,
        _ => Template::Qwen3_5 { json: true },
    };
    let model = Model {
        id: "any".into(),
        tk: &tk,
        template: &template,
        stops: template.stops(&tk).unwrap(),
        draw: Draw::new(0.0, 0),
        seed: 0,
        longest: usize::MAX,
        eyes: Err("no pictures here".into()),
    };
    let other = Tokenizer::parse_json(&std::fs::read(&path).unwrap()).unwrap();
    let mut script = Script::new(other, &template, scripted(replies));
    let size = env("FRUGL_CONTEXT").map_or(32768, |n| n.parse().unwrap());
    let mut context = script.context(size);
    let port = env("FRUGL_PORT").unwrap().parse().unwrap();
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    serve(&listener, &model, &mut context, &mut script, true, None).unwrap();
}
