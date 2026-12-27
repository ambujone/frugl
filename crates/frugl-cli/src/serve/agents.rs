//! Coding agents and SDKs against the server, with a model that writes what a
//! script says. What is tested is what the clients see and which tokens the
//! model reads, so the words of a model do not matter.

use super::*;
use frugl_train::{Feed, Predict};

/// A recurrent model that writes a script: the reply to a prompt that has the
/// results of `n` tool calls is the `n`th. It counts the tokens it reads.
pub(super) struct Script {
    /// What starts and ends a reply.
    start: Vec<u32>,
    end: u32,
    width: usize,
    /// Gives the reply to the text of a prompt.
    say: Box<dyn Fn(&str) -> String>,
    tk: Tokenizer,
    /// The tokens it read, and the first so many of them that each slot saved.
    seen: Vec<u32>,
    saved: Vec<Vec<u32>>,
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
            seen: Vec::new(),
            saved: Vec::new(),
            reply: (usize::MAX, Vec::new()),
            read: 0,
        }
    }
}

impl Predict for Script {
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
        let (tokens, from) = match &feed {
            Feed::Next(k, pos) => (std::slice::from_ref(k), *pos),
            Feed::Window(w, from) => (&w[*from..], *from),
        };
        if from == 0 {
            self.seen.clear();
        }
        // Its state is that after the last token, so it cannot go back.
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
        self.saved
            .resize(self.saved.len().max(slot + 1), Vec::new());
        self.saved[slot] = self.seen.clone();
        Ok(true)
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
    let mut context = Context::new(size, 512, tk.len(), frugl_train::Device::Cpu)
        .recurrent()
        .with_room(1 << 30);
    let port = env("FRUGL_PORT").unwrap().parse().unwrap();
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    serve(&listener, &model, &mut context, &mut script, true, None).unwrap();
}
