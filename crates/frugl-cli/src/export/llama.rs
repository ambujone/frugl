//! llama.cpp's `llama-server`, started for a GGUF file and asked over HTTP.

use frugl_train::json::{Json, quote};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const PROGRAM: &str = "llama-server";

/// The last lines that the server wrote, for when it stops.
const LAST_LINES: usize = 20;

/// How many of the likeliest tokens to ask for at each token of a reply.
const TOP: usize = 10;

/// How long the server may take to load the model. A large file on a slow
/// disk takes minutes.
const LOAD_LIMIT: Duration = Duration::from_secs(10 * 60);

/// Fails if there is no `llama-server` to start.
pub fn find() -> Result<(), String> {
    let run = Command::new(PROGRAM)
        .arg("--version")
        .stdin(Stdio::null())
        .output();
    match run {
        Ok(_) => Ok(()),
        Err(e) => Err(format!(
            "--check runs the file in llama.cpp and cannot start its `{PROGRAM}`: {}. Install \
             llama.cpp and put its programs on the PATH",
            frugl_train::io_message(&e)
        )),
    }
}

/// What llama.cpp makes of a prompt.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Answer {
    /// The conversation as the chat template in the file writes it.
    pub text: String,
    /// The tokens of the prompt.
    pub prompt: Vec<u32>,
    /// The tokens of the reply, with the one that ended it.
    pub tokens: Vec<u32>,
    /// The likeliest tokens at each token of the reply, with the logarithms
    /// of their probabilities.
    pub top: Vec<Vec<(u32, f64)>>,
}

/// A running `llama-server`, which ends with this value.
pub struct Server {
    child: Child,
    port: u16,
    last: Arc<Mutex<VecDeque<String>>>,
    reader: Option<JoinHandle<()>>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        // The reader ends with the output. That can stay open longer than the
        // server if `llama-server` is a script, so nothing waits for it.
        let _ = self.child.wait();
    }
}

impl Server {
    /// Starts the server for the file `gguf` with a context of `context`
    /// tokens and waits until it has loaded the model.
    pub fn start(gguf: &Path, context: usize) -> Result<Server, String> {
        // The system picks a free port, which the server then takes.
        let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .and_then(|l| l.local_addr())
            .map_err(|e| format!("no free port: {}", frugl_train::io_message(&e)))?
            .port();
        let mut child = Command::new(PROGRAM)
            .arg("-m")
            .arg(gguf)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["-c", &context.to_string(), "-np", "1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{PROGRAM}: {}", frugl_train::io_message(&e)))?;
        let last = Arc::new(Mutex::new(VecDeque::new()));
        let (lines, stderr) = (last.clone(), child.stderr.take().expect("it is piped"));
        // The server stops if nobody reads what it writes.
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                let mut lines = lines.lock().unwrap();
                if lines.len() == LAST_LINES {
                    lines.pop_front();
                }
                lines.push_back(String::from_utf8_lossy(&line).into_owned());
            }
        });
        let mut server = Server {
            child,
            port,
            last,
            reader: Some(reader),
        };
        let loaded = wait_until_loaded(port, LOAD_LIMIT, || {
            let status = server.child.try_wait().ok()??;
            if let Some(reader) = server.reader.take() {
                let _ = reader.join();
            }
            Some(format!("stopped with {status}"))
        });
        if let Err(e) = loaded {
            let last = server.last.lock().unwrap();
            let last: Vec<&str> = last.iter().map(String::as_str).collect();
            return Err(format!("{PROGRAM} {e}:\n{}", last.join("\n")));
        }
        Ok(server)
    }

    fn ask(&self, method: &str, path: &str, body: &str) -> Result<Json, String> {
        let bad = |e: String| format!("{PROGRAM} {path}: {e}");
        let (status, answer) = request(self.port, method, path, body, None)
            .map_err(|e| bad(frugl_train::io_message(&e).to_string()))?;
        if status != 200 {
            return Err(bad(format!(
                "status {status}: {}",
                String::from_utf8_lossy(&answer).trim()
            )));
        }
        Json::parse(&answer).map_err(bad)
    }

    /// The settings that make a token less likely after it was written, by
    /// name, as the server has them without a request that sets them. Only
    /// those that are on.
    pub fn penalties(&self) -> Result<Vec<(&'static str, f64)>, String> {
        let props = self.ask("GET", "/props", "")?;
        let of = |name| {
            props
                .get("default_generation_settings")?
                .get("params")?
                .get(name)?
                .as_f64()
        };
        let off = [
            ("repeat_penalty", 1.0),
            ("presence_penalty", 0.0),
            ("frequency_penalty", 0.0),
            ("dry_multiplier", 0.0),
        ];
        Ok((off.into_iter())
            .filter_map(|(name, off)| Some((name, of(name).filter(|&v| v != off)?)))
            .collect())
    }

    /// The most likely reply of up to `max` tokens to the conversation
    /// `messages`, a JSON list. `date` is the day that Llama 3's template
    /// writes. The server's own settings stay as they are otherwise.
    pub fn reply(&self, messages: &str, date: Option<&str>, max: usize) -> Result<Answer, String> {
        // As frugl writes it: without thinking and with a date that stays.
        let date = date.map_or(String::new(), |d| format!(r#","date_string":{}"#, quote(d)));
        let v = self.ask(
            "POST",
            "/apply-template",
            &format!(
                r#"{{"messages":{messages},"chat_template_kwargs":{{"enable_thinking":false{date}}}}}"#
            ),
        )?;
        let text = v.get("prompt").and_then(Json::as_str);
        let text = text.ok_or_else(|| format!("{PROGRAM} /apply-template gave no prompt"))?;
        let v = self.ask(
            "POST",
            "/tokenize",
            &format!(
                r#"{{"content":{},"add_special":true,"parse_special":true}}"#,
                quote(text)
            ),
        )?;
        let prompt = tokens(&v).ok_or_else(|| format!("{PROGRAM} /tokenize gave no tokens"))?;
        let v = self.ask(
            "POST",
            "/completion",
            &format!(
                r#"{{"prompt":{},"n_predict":{max},"temperature":0,"n_probs":{TOP},"return_tokens":true,"cache_prompt":false}}"#,
                quote(text)
            ),
        )?;
        let reply = tokens(&v).ok_or_else(|| format!("{PROGRAM} /completion gave no tokens"))?;
        Ok(Answer {
            text: text.to_string(),
            prompt,
            tokens: reply,
            top: likeliest(&v),
        })
    }
}

/// Waits until the server on `port` has loaded its model. Fails after `limit`
/// or when `stopped` says how the server ended.
fn wait_until_loaded(
    port: u16,
    limit: Duration,
    mut stopped: impl FnMut() -> Option<String>,
) -> Result<(), String> {
    let start = Instant::now();
    loop {
        // A server that hangs may take the request and never answer it.
        let left = limit.saturating_sub(start.elapsed());
        if left.is_zero() {
            return Err(format!(
                "did not load the model in {} seconds. Its last lines",
                limit.as_secs()
            ));
        }
        // It answers 503 while it loads.
        if let Ok((200, _)) = request(port, "GET", "/health", "", Some(left)) {
            return Ok(());
        }
        if let Some(how) = stopped() {
            return Err(how);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The token ids in member `tokens` of `v`.
fn tokens(v: &Json) -> Option<Vec<u32>> {
    let Some(Json::Arr(list)) = v.get("tokens") else {
        return None;
    };
    list.iter().map(|t| Some(t.as_u64()? as u32)).collect()
}

/// The likeliest tokens at each token of the reply `v`.
fn likeliest(v: &Json) -> Vec<Vec<(u32, f64)>> {
    let list = |v: Option<&Json>| match v {
        Some(Json::Arr(list)) => list.clone(),
        _ => Vec::new(),
    };
    let one = |t: &Json| Some((t.get("id")?.as_u64()? as u32, t.get("logprob")?.as_f64()?));
    list(v.get("completion_probabilities"))
        .iter()
        .map(|at| {
            list(at.get("top_logprobs"))
                .iter()
                .filter_map(one)
                .collect()
        })
        .collect()
}

/// Sends a request to the server on `port` of this computer. Returns the
/// status and the body of the answer. Fails if the server says nothing for
/// `limit`.
fn request(
    port: u16,
    method: &str,
    path: &str,
    body: &str,
    limit: Option<Duration>,
) -> std::io::Result<(u16, Vec<u8>)> {
    let mut conn = TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
    conn.set_read_timeout(limit)?;
    // An answer in HTTP/1.0 comes whole and not in chunks.
    write!(
        conn,
        "{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut conn = BufReader::new(conn);
    let bad = || std::io::Error::other("not an HTTP answer");
    let mut line = String::new();
    conn.read_line(&mut line)?;
    let status = line.split(' ').nth(1).and_then(|s| s.parse().ok());
    let status = status.ok_or_else(bad)?;
    let mut length = None;
    loop {
        line.clear();
        if conn.read_line(&mut line)? == 0 {
            return Err(bad());
        }
        match line.trim_end().split_once(':') {
            Some((name, value)) if name.eq_ignore_ascii_case("content-length") => {
                length = value.trim().parse().ok();
            }
            Some(_) => {}
            None if line.trim_end().is_empty() => break,
            None => return Err(bad()),
        }
    }
    let mut answer = Vec::new();
    match length {
        Some(n) => {
            conn.take(n).read_to_end(&mut answer)?;
            if (answer.len() as u64) < n {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
        }
        None => {
            conn.read_to_end(&mut answer)?;
        }
    }
    Ok((status, answer))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Answers one request with `answer` and gives what was asked.
    fn once(answer: &'static str) -> (u16, JoinHandle<crate::http::Request>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let asked = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let r = crate::http::read_request(&mut conn).unwrap();
            conn.write_all(answer.as_bytes()).unwrap();
            r
        });
        (port, asked)
    }

    #[test]
    fn asks_over_http() {
        let (port, asked) = once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}more");
        assert_eq!(
            request(port, "POST", "/tokenize", "[1]", None).unwrap(),
            (200, b"{}".to_vec())
        );
        let r = asked.join().unwrap();
        assert_eq!(
            (r.method.as_str(), r.path.as_str(), &r.body[..]),
            ("POST", "/tokenize", &b"[1]"[..])
        );
        let (port, _asked) = once("HTTP/1.1 503 Service Unavailable\r\n\r\nloading");
        assert_eq!(
            request(port, "GET", "/health", "", None).unwrap(),
            (503, b"loading".to_vec())
        );
        let (port, _asked) = once("HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nshort");
        assert!(request(port, "GET", "/props", "", None).is_err());
        let (port, _asked) = once("nonsense\r\n\r\n");
        assert!(request(port, "GET", "/props", "", None).is_err());
    }

    #[test]
    fn stops_waiting_for_a_server() {
        let (port, _asked) = once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        assert_eq!(
            wait_until_loaded(port, Duration::from_secs(60), || None),
            Ok(())
        );
        // It takes the request and never answers.
        let hangs = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = hangs.local_addr().unwrap().port();
        let e = wait_until_loaded(port, Duration::from_millis(200), || None).unwrap_err();
        assert!(e.starts_with("did not load the model in"), "{e}");
        // Nobody listens, as when the server hangs before it opens the port.
        drop(hangs);
        let e = wait_until_loaded(port, Duration::from_millis(200), || None).unwrap_err();
        assert!(e.starts_with("did not load the model in"), "{e}");
        let ended = || Some("stopped with 1".to_string());
        assert_eq!(
            wait_until_loaded(port, Duration::from_secs(60), ended),
            Err("stopped with 1".to_string())
        );
    }

    #[test]
    fn reads_an_answer() {
        let v = Json::parse(
            br#"{"tokens":[5,2],"completion_probabilities":[
            {"id":5,"top_logprobs":[{"id":5,"logprob":-0.5},{"id":7,"logprob":-1.5}]},
            {"id":2,"top_logprobs":[{"id":2,"logprob":-0.25}]}]}"#,
        )
        .unwrap();
        assert_eq!(tokens(&v), Some(vec![5, 2]));
        assert_eq!(
            likeliest(&v),
            [vec![(5, -0.5), (7, -1.5)], vec![(2, -0.25)]]
        );
        assert_eq!(tokens(&Json::Null), None);
    }
}
