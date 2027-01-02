//! Coding agents and SDKs against the server, with a model that writes what a
//! script says. What is tested is what the clients see and which tokens the
//! model reads, so the words of a model do not matter.

use super::*;
use frugl_train::{Feed, Predict};

/// A model that writes a script: the reply to a prompt that has the results of
/// `n` tool calls is the `n`th. It counts the tokens it reads. It is
/// recurrent unless its template is that of Qwen3, as those models are.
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
            recurrent: *template != Template::Qwen3,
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
                    || prompt.contains(&format!("<name>{name}</name>"))
            }
            None => true,
        };
        let reply = replies.get(n).filter(known);
        reply.map_or("All done.", |r| r).into()
    })
}

fn scripted_model<'a>(tk: &'a Tokenizer, template: &'a Told) -> Model<'a> {
    Model {
        id: "any".into(),
        tk,
        template,
        stops: template.stops(tk).unwrap(),
        draw: Draw::new(0.0, 0),
        seed: 0,
        longest: usize::MAX,
        eyes: Err("no pictures here".into()),
    }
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
        Some("dory2") => Template::Nemotron3 {
            trims: false,
            keeps: false,
            json: false,
        },
        _ => Template::Qwen3_5 { json: true },
    };
    let template = Told::from(template);
    let model = scripted_model(&tk, &template);
    let other = Tokenizer::parse_json(&std::fs::read(&path).unwrap()).unwrap();
    let mut script = Script::new(other, &template, scripted(replies));
    let size = env("FRUGL_CONTEXT").map_or(32768, |n| n.parse().unwrap());
    let mut context = script.context(size);
    let port = env("FRUGL_PORT").unwrap().parse().unwrap();
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    serve(&listener, &model, &mut context, &mut script, true, None).unwrap();
}

/// The body of the next recorded request, which holds only what differs from
/// the one `before`.
fn whole(before: &Json, r: &Json) -> Json {
    let Json::Obj(old) = before else {
        panic!("a body is an object")
    };
    let list = |v: Option<&Json>| match v {
        Some(Json::Arr(a)) => a.clone(),
        _ => Vec::new(),
    };
    let Some(Json::Obj(change)) = r.get("change") else {
        panic!("no change")
    };
    let said = ["messages", "input"]
        .into_iter()
        .find(|k| r.get(k).is_some());
    let said = said.unwrap();
    let mut talk = list(before.get(said));
    talk.truncate(r.get("held").unwrap().tojson().parse().unwrap());
    talk.extend(list(r.get(said)));
    let gone = list(r.get("gone"));
    let stays = |k: &String| {
        k != said && change.iter().all(|c| c.0 != *k) && gone.iter().all(|g| g.as_str() != Some(k))
    };
    let mut body: Vec<_> = old.iter().filter(|m| stays(&m.0)).cloned().collect();
    body.extend(change.iter().cloned());
    body.push((said.to_string(), Json::Arr(talk)));
    Json::Obj(body)
}

/// Whether `v` has the types, members and choices of `schema`, read apart
/// from the code that keeps a reply to it.
fn fits(schema: &Json, v: &Json) -> bool {
    let each = |k: &str| match schema.get(k) {
        Some(Json::Arr(a)) => Some(a.clone()),
        _ => None,
    };
    let is = |t: &Json| match (t.as_str().unwrap(), v) {
        ("integer", Json::Num(n)) => n.parse::<i64>().is_ok(),
        ("string", Json::Str(_))
        | ("number", Json::Num(_))
        | ("boolean", Json::Bool(_))
        | ("array", Json::Arr(_))
        | ("object", Json::Obj(_))
        | ("null", Json::Null) => true,
        _ => false,
    };
    let typed = match schema.get("type") {
        Some(Json::Arr(types)) => types.iter().any(is),
        Some(t) => is(t),
        None => true,
    };
    let any = ["anyOf", "oneOf"]
        .iter()
        .all(|k| each(k).is_none_or(|a| a.iter().any(|s| fits(s, v))));
    let chosen = each("enum").is_none_or(|a| a.contains(v));
    let inside = match v {
        Json::Arr(a) => a
            .iter()
            .all(|x| schema.get("items").is_none_or(|s| fits(s, x))),
        Json::Obj(members) => {
            let known = |k: &str| schema.get("properties").and_then(|p| p.get(k));
            let open = schema.get("additionalProperties") != Some(&Json::Bool(false));
            each("required").is_none_or(|r| r.iter().all(|k| v.get(k.as_str().unwrap()).is_some()))
                && members
                    .iter()
                    .all(|(k, x)| known(k).map_or(open, |s| fits(s, x)))
        }
        _ => true,
    };
    typed && any && chosen && inside
}

/// The name and the arguments of each tool call in the response `out`, and
/// whether it ends as its API says.
fn calls(out: &str, path: &str) -> (Vec<(String, Json)>, bool) {
    let body = out.split_once("\r\n\r\n").unwrap().1;
    let stream = out.contains("text/event-stream");
    let data = |l: &str| Json::parse(l.strip_prefix("data: ")?.as_bytes()).ok();
    let events: Vec<Json> = match stream {
        true => body.lines().filter_map(data).collect(),
        false => vec![Json::parse(body.as_bytes()).unwrap()],
    };
    let ends = !stream
        || match path {
            messages::PATH => body.contains("event: message_stop"),
            responses::PATH => body.contains("event: response.completed"),
            _ => body.ends_with("data: [DONE]\n\n"),
        };
    // Each API has the call as an object somewhere in an event.
    fn find(v: &Json, got: &mut Vec<(String, Json)>) {
        let text = |k: &str| v.get(k).and_then(Json::as_str);
        let name = || text("name").unwrap().to_string();
        match v {
            Json::Arr(a) => a.iter().for_each(|x| find(x, got)),
            Json::Obj(_) if text("type") == Some("tool_use") => {
                got.push((name(), v.get("input").unwrap().clone()))
            }
            Json::Obj(_)
                if text("arguments").is_some_and(|a| !a.is_empty()) && v.get("name").is_some() =>
            {
                got.push((
                    name(),
                    Json::parse(text("arguments").unwrap().as_bytes()).unwrap(),
                ))
            }
            Json::Obj(members) => members.iter().for_each(|m| find(&m.1, got)),
            _ => {}
        }
    }
    let mut got: Vec<(String, Json)> = Vec::new();
    for e in &events {
        let kind = e.get("type").and_then(Json::as_str);
        match kind {
            // The parts of a call follow its start.
            Some("content_block_delta") => {
                if let Some(part) = e.get("delta").and_then(|d| d.get("partial_json")) {
                    got.last_mut().unwrap().1 =
                        Json::parse(part.as_str().unwrap().as_bytes()).unwrap();
                }
            }
            Some(k) if k.starts_with("response.") && k != "response.output_item.done" => {}
            _ => find(e, &mut got),
        }
    }
    (got, ends)
}

/// The schema of the tool `name` among the `tools` of a request.
fn schema<'a>(tools: &'a Json, name: &str) -> Option<&'a Json> {
    let Json::Arr(tools) = tools else { return None };
    tools.iter().find_map(|t| {
        let f = t.get("function").unwrap_or(t);
        if let Some(inner) = f.get("tools") {
            return schema(inner, name);
        }
        let own = f.get("name").and_then(Json::as_str) == Some(name);
        f.get("parameters")
            .or(f.get("input_schema"))
            .filter(|_| own)
    })
}

/// The response of the server to the `n`th request.
fn ask(
    model: &Model,
    context: &mut Context,
    script: &mut Script,
    kept: &mut Kept,
    n: usize,
    request: ChatRequest,
) -> String {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let mut conn = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let job = Job {
        run: None,
        request,
        out: tests::out_to(listener.accept().unwrap().0),
        came: Instant::now(),
        held: None,
    };
    answer(model, context, script, true, kept, n, job);
    let mut out = String::new();
    std::io::Read::read_to_string(&mut conn, &mut out).unwrap();
    out
}

/// A tool call that a JSON reply quotes stays text and is not run.
#[test]
fn a_call_inside_json_is_text() {
    let (tk, template) = (
        tests::byte_tokenizer(),
        Told::from(Template::Qwen3_5 { json: true }),
    );
    let model = scripted_model(&tk, &template);
    let call = "<tool_call><function=add><parameter=a>7</parameter></function></tool_call>";
    let reply = format!(r#"{{"note": "{call}"}}"#);
    let body = r#"{"messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"type": "function", "function": {"name": "add", "parameters": {
            "type": "object", "properties": {"a": {"type": "integer"}}}}}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": {
            "type": "object", "properties": {"note": {"type": "string"}},
            "required": ["note"], "additionalProperties": false}}}}"#;
    let request = parse_chat(body.as_bytes(), model.accepts());
    let request = request.unwrap_or_else(|e| panic!("{}", e.message));
    let say = scripted(vec![reply.clone()]);
    let mut script = Script::new(tests::byte_tokenizer(), &template, say);
    let mut context = script.context(1 << 13);
    let mut kept = Kept::new(0);
    let out = ask(&model, &mut context, &mut script, &mut kept, 0, request);
    let content = format!(r#""content":{}"#, quote(&reply));
    assert!(out.contains(&content), "{out}");
    assert!(calls(&out, "/v1/chat/completions").0.is_empty(), "{out}");
}

/// The requests that real agents and SDKs sent through a task of ten tool
/// calls get the same calls again. Each fits the schema of its tool, each
/// stream has its end, and no token of a prompt that a client goes on with is
/// read twice. `bench/agents/run.py --keep` wrote them.
#[test]
fn replays_the_agents() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/agents");
    let files: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|f| f.unwrap().path())
        .collect();
    assert_eq!(files.len(), 22);
    std::thread::scope(|s| {
        for file in &files {
            s.spawn(move || replay(file));
        }
    });
}

fn replay(file: &std::path::Path) {
    let client = file.file_stem().unwrap().to_str().unwrap();
    let kept = Json::parse(&std::fs::read(file).unwrap()).unwrap();
    let (Some(Json::Arr(replies)), Some(Json::Arr(requests))) =
        (kept.get("replies"), kept.get("requests"))
    else {
        panic!("{client}: no requests")
    };
    let (tk, template) = (
        tests::byte_tokenizer(),
        Told::from(Template::Qwen3_5 { json: true }),
    );
    let model = scripted_model(&tk, &template);
    let replies = replies
        .iter()
        .map(|r| r.as_str().unwrap().to_string())
        .collect();
    let mut script = Script::new(tests::byte_tokenizer(), &template, scripted(replies));
    let mut context = script.context(1 << 17);
    let mut kept = Kept::new(0);
    let block = template.think_block().len();
    let (mut body, mut count, mut on) = (Json::Obj(Vec::new()), 0, 0);
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for (n, r) in requests.iter().enumerate() {
        let path = r
            .get("path")
            .unwrap()
            .as_str()
            .unwrap()
            .split('?')
            .next()
            .unwrap();
        body = whole(&body, r);
        let text = body.tojson();
        let request = match path {
            messages::PATH => messages::parse(text.as_bytes(), model.accepts(), false),
            responses::PATH => responses::parse(text.as_bytes(), model.accepts()),
            _ => parse_chat(text.as_bytes(), model.accepts()),
        };
        let request = request.unwrap_or_else(|e| panic!("{client} {n}: {}", e.message));
        let before = script.read;
        let out = ask(&model, &mut context, &mut script, &mut kept, n, request);
        assert!(out.starts_with("HTTP/1.1 200"), "{client} {n}: {out}");
        let (got, ends) = calls(&out, path);
        assert!(ends, "{client} {n}: {out}");
        assert!(!out.contains("<function="), "{client} {n}: {out}");
        for (name, args) in &got {
            let schema = schema(body.get("tools").unwrap(), name).unwrap();
            assert!(fits(schema, args), "{client} {n}: {name} {}", args.tojson());
        }
        count += got.iter().filter(|c| c.0 != "respond_in_schema").count();
        // The prompt ends where the reply starts.
        let prompt = script.seen[..script.reply.0].to_vec();
        let read = script.read - before - (script.seen.len() - prompt.len());
        // The template leaves the think block of the last question out.
        let goes_on = |p: &&Vec<u32>| prompt.starts_with(&p[..p.len() - block]);
        if let Some(p) = prompts.iter().filter(goes_on).max_by_key(|p| p.len()) {
            let same = if prompt.starts_with(p) {
                p.len()
            } else {
                p.len() - block
            };
            assert!(
                read <= prompt.len() - same,
                "{client} {n}: read {read} of {}, {same} are old",
                prompt.len()
            );
            on += 1;
        }
        prompts.push(prompt);
    }
    let want = 10 + usize::from(["mini", "smolagents"].contains(&client));
    assert_eq!(count, want, "{client}");
    assert!(on >= 5, "{client}: {on}");
}
