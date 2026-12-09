//! `frugl serve`: OpenAI's chat completions API over HTTP/1.1 on
//! 127.0.0.1, so that agents and other clients can talk to a model.
//!
//! A thread for each connection reads its request and answers what it can
//! on its own: the list of models and malformed requests. Chat requests
//! wait in a queue for the one thread that runs the model, which answers
//! them in order. That thread keeps the conversation of the last request
//! in the KV cache, so a request that continues it is read only from
//! where it differs.

use frugl_train::json::{Json, quote};
use frugl_train::{
    Context, Draw, End, Logits, Message, Read, Rng, Role, Template, Tokenizer, Utf8,
};
use std::io::{BufRead, BufReader, Read as _, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime};

/// The model that answers, and what a request that gives none of its own
/// draws with.
pub struct Model<'a> {
    /// What `/v1/models` calls it.
    pub id: String,
    pub tk: &'a Tokenizer,
    pub template: &'a Template,
    /// The tokens that end a reply.
    pub stops: Vec<u32>,
    /// How to draw the tokens of a request that does not say.
    pub draw: Draw,
    /// Seeds the draws of requests without a `seed`.
    pub seed: u64,
}

/// Answers the requests that come to `listener` until the process ends,
/// with `logits`, which keeps a KV cache if `cache` is set, and the
/// tokens it holds in `context`.
pub fn serve(
    listener: &TcpListener,
    model: &Model,
    context: &mut Context,
    logits: &mut Logits,
    cache: bool,
) -> Result<(), String> {
    let (queue, jobs) = mpsc::channel::<Job>();
    let id = &model.id;
    std::thread::scope(|s| {
        s.spawn(move || {
            for conn in listener.incoming() {
                let Ok(conn) = conn else { continue };
                let queue = queue.clone();
                s.spawn(move || accept(conn, id, &queue));
            }
        });
        let mut rng = Rng(model.seed);
        for (n, job) in jobs.into_iter().enumerate() {
            answer(model, context, logits, cache, &mut rng, n + 1, job);
        }
    });
    Ok(())
}

/// A chat request that waits for the model.
struct Job {
    request: ChatRequest,
    conn: TcpStream,
    /// When the request came.
    came: Instant,
}

/// The most bytes of a request's line and headers, and of its body.
const MAX_HEAD: usize = 64 << 10;
const MAX_BODY: usize = 32 << 20;

/// How long a connection may take to send its request, or to take a
/// part of the reply.
const TIMEOUT: Duration = Duration::from_secs(60);

/// Reads the request of `conn`, answers it or, for a chat request, puts
/// it in the queue.
fn accept(mut conn: TcpStream, id: &str, queue: &mpsc::Sender<Job>) {
    let _ = conn.set_read_timeout(Some(TIMEOUT));
    let _ = conn.set_write_timeout(Some(TIMEOUT));
    let _ = conn.set_nodelay(true);
    let request = match read_request(&mut conn) {
        Ok(r) => r,
        Err(e) => return reply_error(&mut conn, &e),
    };
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/v1/models") => {
            let body = format!(
                r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{},"owned_by":"frugl"}}]}}"#,
                quote(id),
                now()
            );
            let _ = respond(&mut conn, 200, &body);
        }
        ("POST", "/v1/chat/completions") => match parse_chat(&request.body) {
            Ok(request) => {
                // The model's thread runs until the process ends.
                let came = Instant::now();
                let _ = queue.send(Job {
                    request,
                    conn,
                    came,
                });
            }
            Err(e) => reply_error(&mut conn, &e),
        },
        (_, "/v1/models" | "/v1/chat/completions") => {
            let e = ApiError::new(405, format!("{} is not allowed here", request.method));
            reply_error(&mut conn, &e)
        }
        (_, path) => {
            let e = ApiError::new(
                404,
                format!(
                    "no such path `{path}`: frugl serves GET /v1/models and POST /v1/chat/completions"
                ),
            );
            reply_error(&mut conn, &e)
        }
    }
}

/// An HTTP request.
#[derive(Debug, PartialEq)]
struct Request {
    method: String,
    /// The path, without a query.
    path: String,
    body: Vec<u8>,
}

/// Reads one request from `conn`: its line, its headers and a body of
/// `Content-Length` bytes. Says to go on first if the client expects it.
fn read_request<S: std::io::Read + Write>(conn: &mut S) -> Result<Request, ApiError> {
    let mut r = BufReader::new(&mut *conn);
    let mut head = Vec::new();
    loop {
        let start = head.len();
        let n = (&mut r)
            .take((MAX_HEAD + 1 - head.len()) as u64)
            .read_until(b'\n', &mut head)
            .map_err(|e| ApiError::new(400, format!("reading the request: {e}")))?;
        if head.len() > MAX_HEAD {
            return Err(ApiError::new(
                431,
                "the request's headers are too long".into(),
            ));
        }
        if n == 0 {
            return Err(ApiError::new(400, "the request ended early".into()));
        }
        if matches!(&head[start..], b"\r\n" | b"\n") {
            break;
        }
    }
    let (method, path, length, expect) = parse_head(&head)?;
    let mut body = Vec::new();
    if length > 0 {
        if expect {
            let w = r.get_mut();
            let _ = w
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
                .and_then(|_| w.flush());
        }
        body.resize(length, 0);
        r.read_exact(&mut body)
            .map_err(|e| ApiError::new(400, format!("reading the request's body: {e}")))?;
    }
    Ok(Request { method, path, body })
}

/// The method, the path without a query, the length of the body and
/// whether the client waits to be told to send it, from the request line
/// and headers `head`.
fn parse_head(head: &[u8]) -> Result<(String, String, usize, bool), ApiError> {
    let bad = |m: &str| ApiError::new(400, m.to_string());
    let head = std::str::from_utf8(head).map_err(|_| bad("the request's headers are not UTF-8"))?;
    let mut lines = head.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l));
    let line = lines.next().unwrap_or("");
    let mut words = line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (words.next(), words.next(), words.next(), words.next())
    else {
        return Err(bad("a bad request line"));
    };
    if !version.starts_with("HTTP/1.") {
        return Err(bad("frugl serves HTTP/1.1 only"));
    }
    let path = target.split('?').next().unwrap_or("");
    let (mut length, mut expect) = (None, false);
    for line in lines.take_while(|l| !l.is_empty()) {
        let Some((name, value)) = line.split_once(':') else {
            return Err(bad("a header without a `:`"));
        };
        let value = value.trim();
        match name.trim().to_ascii_lowercase().as_str() {
            "content-length" => {
                let n: usize = value.parse().map_err(|_| bad("a bad Content-Length"))?;
                if length.is_some_and(|l| l != n) {
                    return Err(bad("two different Content-Lengths"));
                }
                length = Some(n);
            }
            "transfer-encoding" if !value.eq_ignore_ascii_case("identity") => {
                return Err(ApiError::new(
                    411,
                    "frugl serve reads a body of Content-Length bytes, not a chunked one".into(),
                ));
            }
            "expect" => expect = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
    let length = length.unwrap_or(0);
    if length > MAX_BODY {
        return Err(ApiError::new(
            413,
            format!("the body is longer than {MAX_BODY} bytes"),
        ));
    }
    Ok((method.to_string(), path.to_string(), length, expect))
}

/// What a chat request asks for.
#[derive(Debug, PartialEq)]
struct ChatRequest {
    messages: Vec<Message>,
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    top_k: Option<usize>,
    top_p: Option<f64>,
    min_p: Option<f64>,
    /// Text that ends the reply where it appears, and is left out.
    stop: Vec<String>,
    stream: bool,
    /// Whether a stream ends with the token counts.
    include_usage: bool,
    seed: Option<u64>,
}

/// The chat request of the JSON `body`. Members that frugl does not use,
/// such as `model` and `frequency_penalty`, are ignored. Those that would
/// change the reply in a way frugl cannot do are refused. Besides
/// OpenAI's members it reads `top_k` and `min_p`, as other local servers
/// do.
fn parse_chat(body: &[u8]) -> Result<ChatRequest, ApiError> {
    let bad = |m: String| ApiError::new(400, m);
    let root = Json::parse(body).map_err(|e| bad(format!("the body is not JSON: {e}")))?;
    if !matches!(root, Json::Obj(_)) {
        return Err(bad("the body is not a JSON object".into()));
    }
    for name in ["tools", "functions"] {
        if root.get(name).is_some_and(|t| *t != Json::Arr(Vec::new())) {
            return Err(no_tools(name));
        }
    }
    let Some(Json::Arr(list)) = root.get("messages") else {
        return Err(bad("`messages` must be a list of messages".into()).param("messages"));
    };
    if list.is_empty() {
        return Err(bad("`messages` is empty".into()).param("messages"));
    }
    let mut messages = Vec::with_capacity(list.len());
    for (i, m) in list.iter().enumerate() {
        let at = |e: &str| bad(format!("messages[{i}]: {e}")).param("messages");
        let role = m.get("role").and_then(Json::as_str);
        let role = role.ok_or_else(|| at("no `role` string"))?;
        if role == "tool" || m.get("tool_calls").is_some() || m.get("function_call").is_some() {
            return Err(no_tools("messages"));
        }
        let role = Role::parse(role).ok_or_else(|| {
            at(&format!(
                "the role {role:?} is not system, user or assistant"
            ))
        })?;
        let content = match m.get("content") {
            Some(Json::Str(s)) => s.clone(),
            // A list of parts, of which frugl reads text.
            Some(Json::Arr(parts)) => {
                let mut text = String::new();
                for p in parts {
                    match (p.get("type").and_then(Json::as_str), p.get("text")) {
                        (Some("text"), Some(Json::Str(t))) => text += t,
                        _ => return Err(at("frugl reads only text parts of a message")),
                    }
                }
                text
            }
            _ => return Err(at("no `content` string")),
        };
        messages.push(Message::new(role, &content));
    }
    let number = |name: &'static str| match root.get(name) {
        None => Ok(None),
        Some(v) => (v.as_f64())
            .map(Some)
            .ok_or_else(|| bad(format!("`{name}` must be a number")).param(name)),
    };
    let count = |name: &'static str| match root.get(name) {
        None => Ok(None),
        Some(v) => (v.as_u64())
            .ok_or_else(|| bad(format!("`{name}` must be a whole number")).param(name))
            .map(Some),
    };
    let flag = |v: Option<&Json>, name: &'static str| match v {
        None => Ok(false),
        Some(Json::Bool(b)) => Ok(*b),
        Some(_) => Err(bad(format!("`{name}` must be true or false")).param(name)),
    };
    let max_tokens = match (count("max_completion_tokens")?, count("max_tokens")?) {
        (Some(0), _) | (None, Some(0)) => {
            return Err(bad("the most tokens must be at least 1".into()).param("max_tokens"));
        }
        (a, b) => a.or(b).map(|n| n.min(usize::MAX as u64) as usize),
    };
    let temperature = number("temperature")?;
    if temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
        return Err(bad("`temperature` must be from 0 to 2".into()).param("temperature"));
    }
    let top_p = number("top_p")?;
    if top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
        return Err(bad("`top_p` must be above 0 and at most 1".into()).param("top_p"));
    }
    let min_p = number("min_p")?;
    if min_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
        return Err(bad("`min_p` must be from 0 to 1".into()).param("min_p"));
    }
    let stop = match root.get("stop") {
        None => Vec::new(),
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::Arr(list)) => (list.iter())
            .map(|s| s.as_str().map(str::to_string))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("`stop` must be a string or a list of strings".into()))?,
        Some(_) => return Err(bad("`stop` must be a string or a list of strings".into())),
    };
    if stop.iter().any(String::is_empty) {
        return Err(bad("a `stop` string is empty".into()).param("stop"));
    }
    if count("n")?.is_some_and(|n| n != 1) {
        return Err(bad("frugl writes one reply a request, so `n` must be 1".into()).param("n"));
    }
    let stream = flag(root.get("stream"), "stream")?;
    let options = root.get("stream_options");
    let include_usage = flag(
        options.and_then(|o| o.get("include_usage")),
        "include_usage",
    )?;
    Ok(ChatRequest {
        messages,
        max_tokens,
        temperature,
        top_k: count("top_k")?.map(|k| k.min(usize::MAX as u64) as usize),
        top_p,
        min_p,
        stop,
        stream,
        include_usage,
        seed: count("seed")?,
    })
}

fn no_tools(param: &'static str) -> ApiError {
    ApiError::new(
        400,
        "frugl serve does not support tool calls yet: send messages without tools".into(),
    )
    .param(param)
}

/// An error, as OpenAI's API writes it.
#[derive(Debug, PartialEq)]
struct ApiError {
    status: u16,
    message: String,
    param: Option<&'static str>,
    code: Option<&'static str>,
}

impl ApiError {
    fn new(status: u16, message: String) -> ApiError {
        ApiError {
            status,
            message,
            param: None,
            code: None,
        }
    }

    fn param(mut self, name: &'static str) -> ApiError {
        self.param = Some(name);
        self
    }

    fn json(&self) -> String {
        let kind = match self.status {
            500.. => "server_error",
            404 => "not_found_error",
            _ => "invalid_request_error",
        };
        let opt = |v: Option<&str>| v.map_or("null".to_string(), quote);
        format!(
            r#"{{"error":{{"message":{},"type":"{kind}","param":{},"code":{}}}}}"#,
            quote(&self.message),
            opt(self.param),
            opt(self.code)
        )
    }
}

fn reply_error(conn: &mut TcpStream, e: &ApiError) {
    let _ = respond(conn, e.status, &e.json());
}

/// Writes a whole JSON response and closes the connection.
fn respond(conn: &mut impl Write, status: u16, body: &str) -> std::io::Result<()> {
    write!(
        conn,
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        reason(status),
        body.len()
    )?;
    conn.flush()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    }
}

/// Seconds since 1970, which OpenAI's `created` gives.
fn now() -> u64 {
    let t = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    t.map_or(0, |d| d.as_secs())
}

/// Text that is written a piece at a time and ends before the first of
/// some stop strings. It is given back as soon as no stop string can
/// start in it.
struct StopText<'a> {
    stops: &'a [String],
    text: String,
    /// How much of `text` was given back.
    sent: usize,
    /// Whether a stop string ended the text.
    hit: bool,
}

impl<'a> StopText<'a> {
    fn new(stops: &'a [String]) -> StopText<'a> {
        StopText {
            stops,
            text: String::new(),
            sent: 0,
            hit: false,
        }
    }

    /// Adds `piece` and gives back the text that now follows what was
    /// given back before and that no stop string can start in.
    fn push(&mut self, piece: &str) -> &str {
        if self.hit {
            return "";
        }
        self.text += piece;
        let rest = &self.text[self.sent..];
        let first = (self.stops.iter())
            .filter_map(|s| rest.find(s.as_str()))
            .min();
        let end = match first {
            Some(i) => {
                self.hit = true;
                self.text.truncate(self.sent + i);
                self.text.len()
            }
            // Keep back the longest end of the text that starts a stop
            // string.
            None => (self.sent..=self.text.len())
                .filter(|&k| self.text.is_char_boundary(k))
                .find(|&k| {
                    let tail = &self.text[k..];
                    tail.is_empty() || self.stops.iter().any(|s| s.starts_with(tail))
                })
                .unwrap_or(self.text.len()),
        };
        let from = std::mem::replace(&mut self.sent, end);
        &self.text[from..end]
    }

    /// The text kept back at the end, where no stop string came.
    fn finish(&mut self) -> &str {
        let from = std::mem::replace(&mut self.sent, self.text.len());
        &self.text[from..]
    }
}

/// Runs the chat request of `job`, the `n`th, and writes its reply.
fn answer(
    model: &Model,
    context: &mut Context,
    logits: &mut Logits,
    cache: bool,
    rng: &mut Rng,
    n: usize,
    job: Job,
) {
    let Job {
        request: r,
        mut conn,
        came,
    } = job;
    let started = Instant::now();
    let mut refuse = |e: ApiError| {
        eprintln!("request {n}: refused: {}", e.message);
        reply_error(&mut conn, &e)
    };
    let prompt = match model.template.tokens(model.tk, &r.messages, &[], true) {
        Ok((tokens, _)) => tokens,
        Err(e) => return refuse(ApiError::new(400, e)),
    };
    let size = context.size();
    if prompt.len() >= size {
        let mut e = ApiError::new(
            400,
            format!(
                "the messages take {} tokens with the chat template, and the model reads at \
                 most {}: start frugl serve with a larger --context",
                prompt.len(),
                size - 1
            ),
        )
        .param("messages");
        e.code = Some("context_length_exceeded");
        return refuse(e);
    }
    let cached = context.reuse(&prompt);
    let d = &model.draw;
    let draw = Draw {
        temperature: r.temperature.unwrap_or(d.temperature),
        top_k: r.top_k.unwrap_or(d.top_k),
        top_p: r.top_p.unwrap_or(d.top_p),
        min_p: r.min_p.unwrap_or(d.min_p),
        max: r.max_tokens.unwrap_or(size),
    };
    let mut rng = Rng(r.seed.unwrap_or_else(|| rng.next_u64()));
    let id = format!("chatcmpl-{}-{n}", now());
    let created = now();
    let event = |delta: &str, finish: &str| {
        format!(
            r#"{{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":{},"choices":[{{"index":0,"delta":{delta},"finish_reason":{finish}}}]}}"#,
            quote(&model.id)
        )
    };
    // A stream that the client closed ends the reply.
    let mut gone = false;
    let mut chunk = |conn: &mut TcpStream, json: &str| {
        if !gone {
            let sent = write!(conn, "data: {json}\n\n").and_then(|_| conn.flush());
            gone = sent.is_err();
        }
        !gone
    };
    if r.stream {
        let ok = write!(
            conn,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        if ok.is_err()
            || !chunk(
                &mut conn,
                &event(r#"{"role":"assistant","content":""}"#, "null"),
            )
        {
            return;
        }
    }
    let mut first = None;
    let mut utf8 = Utf8::default();
    let mut text = StopText::new(&r.stop);
    let content = |s: &str| format!(r#"{{"content":{}}}"#, quote(s));
    let result = context.generate(logits, cache, &draw, &model.stops, &mut rng, &mut |k| {
        first.get_or_insert_with(|| started.elapsed());
        let new = text.push(&utf8.push(&model.tk.tokens[k as usize]));
        if r.stream && !new.is_empty() && !chunk(&mut conn, &event(&content(new), "null")) {
            return false;
        }
        !text.hit
    });
    let (end, read) = match result {
        Ok(r) => r,
        Err(e) => {
            eprintln!("request {n}: error: {e}");
            let e = ApiError::new(500, e);
            match r.stream {
                true => chunk(&mut conn, &e.json()),
                false => respond(&mut conn, e.status, &e.json()).is_ok(),
            };
            return;
        }
    };
    // A prefill reads the whole prompt again.
    let cached = match read {
        Read::Steps(_) => cached,
        Read::Prefill(_) => 0,
    };
    let rest = text.push(&utf8.finish()).to_string() + text.finish();
    let written = context.tokens().len() - prompt.len();
    let finish = match (text.hit, end) {
        (true, _) | (_, End::Stop) => "stop",
        (_, End::Length | End::Context) => "length",
    };
    let usage = format!(
        r#"{{"prompt_tokens":{},"completion_tokens":{written},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{cached}}}}}"#,
        prompt.len(),
        prompt.len() + written
    );
    if r.stream {
        if !rest.is_empty() {
            chunk(&mut conn, &event(&content(&rest), "null"));
        }
        chunk(&mut conn, &event("{}", &format!("\"{finish}\"")));
        if r.include_usage {
            chunk(
                &mut conn,
                &format!(
                    r#"{{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":{},"choices":[],"usage":{usage}}}"#,
                    quote(&model.id)
                ),
            );
        }
        let _ = write!(conn, "data: [DONE]\n\n").and_then(|_| conn.flush());
    } else {
        let body = format!(
            r#"{{"id":"{id}","object":"chat.completion","created":{created},"model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{}}},"finish_reason":"{finish}"}}],"usage":{usage}}}"#,
            quote(&model.id),
            quote(&text.text)
        );
        let _ = respond(&mut conn, 200, &body);
    }
    let read = match read {
        Read::Steps(k) => format!("read {k} new one at a time"),
        Read::Prefill(k) => format!("read all {k} in a prefill"),
    };
    let first = first.map_or("no token".into(), |t| {
        format!("first token after {:.3} s", t.as_secs_f64())
    });
    let waited = started - came;
    let waited = match waited > Duration::from_millis(10) {
        true => format!(" after {:.3} s in the queue", waited.as_secs_f64()),
        false => String::new(),
    };
    eprintln!(
        "request {n}{waited}: {} prompt tokens, {cached} in the cache, {read}, {first}, \
         {written} tokens in {:.3} s, {finish}{}",
        prompt.len(),
        started.elapsed().as_secs_f64(),
        if gone { ", the client left" } else { "" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A connection whose client sent `input`.
    struct Conn {
        input: std::io::Cursor<Vec<u8>>,
        output: Vec<u8>,
    }

    impl std::io::Read for Conn {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.input.read(buf)
        }
    }

    impl Write for Conn {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.output.write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn read(input: &str) -> (Result<Request, ApiError>, String) {
        let mut c = Conn {
            input: std::io::Cursor::new(input.as_bytes().to_vec()),
            output: Vec::new(),
        };
        let r = read_request(&mut c);
        (r, String::from_utf8(c.output).unwrap())
    }

    #[test]
    fn reads_a_request() {
        let (r, out) = read(
            "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: a\r\ncontent-length: 4\r\n\r\nabcdEXTRA",
        );
        let want = Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: b"abcd".to_vec(),
        };
        assert_eq!(r, Ok(want));
        assert_eq!(out, "");
        // curl asks to be told to go on before it sends a long body.
        let (r, out) =
            read("POST / HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\nhi");
        assert_eq!(r.unwrap().body, b"hi");
        assert_eq!(out, "HTTP/1.1 100 Continue\r\n\r\n");
        // Bare newlines end lines too, and a GET has no body.
        let (r, _) = read("GET /v1/models HTTP/1.0\nAccept: */*\n\n");
        assert_eq!(r.unwrap().path, "/v1/models");
    }

    #[test]
    fn refuses_bad_requests() {
        let status = |input: &str| read(input).0.unwrap_err().status;
        assert_eq!(status("GET /\r\n\r\n"), 400);
        assert_eq!(status("GET / SPDY/3\r\n\r\n"), 400);
        assert_eq!(status("GET / HTTP/1.1\r\nHost a\r\n\r\n"), 400);
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: x\r\n\r\n"), 400);
        assert_eq!(
            status("POST / HTTP/1.1\r\nContent-Length: 1\r\ncontent-length: 2\r\n\r\nab"),
            400
        );
        assert_eq!(
            status("POST / HTTP/1.1\r\nContent-Length: 9\r\n\r\nshort"),
            400
        );
        assert_eq!(
            status("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"),
            411
        );
        let huge = format!(
            "POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY + 1
        );
        assert_eq!(status(&huge), 413);
        let long = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEAD));
        assert_eq!(status(&long), 431);
        assert_eq!(status("GET / HTTP/1.1\r\nHost: a\r\n"), 400);
    }

    #[test]
    fn reads_a_chat_request() {
        let body = r#"{"model": "x", "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": "c", "name": "bot"}],
            "max_tokens": 5, "temperature": 0, "top_p": 0.9, "top_k": 20, "min_p": 0.05,
            "stop": "\n", "stream": true,
            "stream_options": {"include_usage": true}, "seed": 7, "n": 1, "tools": [],
            "frequency_penalty": 0}"#;
        let m = Message::new;
        let want = ChatRequest {
            messages: vec![
                m(Role::System, "Be brief."),
                m(Role::User, "ab"),
                m(Role::Assistant, "c"),
            ],
            max_tokens: Some(5),
            temperature: Some(0.0),
            top_k: Some(20),
            top_p: Some(0.9),
            min_p: Some(0.05),
            stop: vec!["\n".into()],
            stream: true,
            include_usage: true,
            seed: Some(7),
        };
        assert_eq!(parse_chat(body.as_bytes()), Ok(want));
        let r = parse_chat(br#"{"messages": [{"role": "user", "content": "hi"}], "stop": ["a", "b"], "max_completion_tokens": 3, "max_tokens": 9}"#);
        let r = r.unwrap();
        assert_eq!(
            (r.stop, r.max_tokens, r.stream),
            (vec!["a".into(), "b".into()], Some(3), false)
        );
    }

    #[test]
    fn refuses_bad_chat_requests() {
        let user = r#"[{"role": "user", "content": "hi"}]"#;
        let tools = "frugl serve does not support tool calls yet";
        for (body, want, param) in [
            ("[]".to_string(), "the body is not a JSON object", None),
            ("{".into(), "the body is not JSON", None),
            ("{}".into(), "`messages` must be a list", Some("messages")),
            (
                r#"{"messages": []}"#.into(),
                "`messages` is empty",
                Some("messages"),
            ),
            (
                format!(r#"{{"messages": {user}, "tools": [{{"type": "function"}}]}}"#),
                tools,
                Some("tools"),
            ),
            (
                r#"{"messages": [{"role": "tool", "content": "1", "tool_call_id": "a"}]}"#.into(),
                tools,
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "critic", "content": "1"}]}"#.into(),
                r#"messages[0]: the role "critic" is not system, user or assistant"#,
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}"#.into(),
                "messages[0]: frugl reads only text parts",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user"}]}"#.into(),
                "messages[0]: no `content` string",
                Some("messages"),
            ),
            (
                format!(r#"{{"messages": {user}, "temperature": 3}}"#),
                "`temperature` must be from 0 to 2",
                Some("temperature"),
            ),
            (
                format!(r#"{{"messages": {user}, "top_p": 0}}"#),
                "`top_p` must be above 0",
                Some("top_p"),
            ),
            (
                format!(r#"{{"messages": {user}, "min_p": 1.5}}"#),
                "`min_p` must be from 0 to 1",
                Some("min_p"),
            ),
            (
                format!(r#"{{"messages": {user}, "top_k": -1}}"#),
                "`top_k` must be a whole number",
                Some("top_k"),
            ),
            (
                format!(r#"{{"messages": {user}, "max_tokens": 0}}"#),
                "at least 1",
                Some("max_tokens"),
            ),
            (
                format!(r#"{{"messages": {user}, "max_tokens": 1.5}}"#),
                "`max_tokens` must be a whole number",
                Some("max_tokens"),
            ),
            (
                format!(r#"{{"messages": {user}, "stop": [""]}}"#),
                "a `stop` string is empty",
                Some("stop"),
            ),
            (
                format!(r#"{{"messages": {user}, "n": 2}}"#),
                "`n` must be 1",
                Some("n"),
            ),
            (
                format!(r#"{{"messages": {user}, "stream": "yes"}}"#),
                "`stream` must be true or false",
                Some("stream"),
            ),
        ] {
            let e = parse_chat(body.as_bytes()).unwrap_err();
            assert_eq!(e.status, 400, "{body}");
            assert!(e.message.contains(want), "{body}: {}", e.message);
            assert_eq!(e.param, param, "{body}");
        }
    }

    #[test]
    fn errors_are_openai_json() {
        let mut e = ApiError::new(400, "too \"long\"".into()).param("messages");
        e.code = Some("context_length_exceeded");
        assert_eq!(
            e.json(),
            r#"{"error":{"message":"too \"long\"","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}"#
        );
        let mut out = Vec::new();
        respond(&mut out, 404, "{}").unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n\
             Content-Length: 2\r\nConnection: close\r\n\r\n{}"
        );
    }

    /// Text is given back as soon as no stop string can start in it, and
    /// ends before the first stop string.
    #[test]
    fn stop_strings_end_the_text() {
        let stops = ["END".to_string(), "\n\n".to_string()];
        let mut t = StopText::new(&stops);
        let pieces: Vec<String> = ["Hi", " E", "N", "d.", "\n", "x\n", "\nmore"]
            .iter()
            .map(|p| t.push(p).to_string())
            .collect();
        assert_eq!(pieces, ["Hi", " ", "", "ENd.", "", "\nx", ""]);
        assert!(t.hit);
        assert_eq!(t.text, "Hi ENd.\nx");
        assert_eq!(t.push("more"), "");
        // Without a stop string the text kept back comes at the end.
        let mut t = StopText::new(&stops);
        assert_eq!(t.push("aE"), "a");
        assert_eq!(t.finish(), "E");
        assert!(!t.hit);
        // Characters are kept back whole.
        let stops = ["é!".to_string()];
        let mut t = StopText::new(&stops);
        assert_eq!(t.push("aé"), "a");
        assert_eq!(t.push("é"), "é");
        assert_eq!(t.push("!"), "");
        assert_eq!(t.text, "aé");
    }
}
