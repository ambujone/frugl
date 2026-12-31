//! Talking to a trained model on the page. The model runs in a `frugl serve`
//! of its own, which starts with the first message. The page talks to it
//! through this server, which checks who asks.

use super::App;
use super::run::{LEARNED, Phase, SYSTEM, error_of};
use crate::http::HttpError;
use crate::hub;
use frugl_train::json::{Json, quote};
use frugl_train::names;
use std::fs::File;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

/// The most tokens of an answer.
const TOKENS: usize = 512;

/// What the server of the model prints, in the folder of the run.
const OUTPUT: &str = "chat.txt";

/// The `frugl serve` of a trained model. It stops when this is dropped, and
/// when this process ends in any way, as that closes its stdin.
pub struct Chat {
    server: Child,
    port: u16,
    dir: PathBuf,
}

impl Drop for Chat {
    fn drop(&mut self) {
        let _ = self.server.kill();
        let _ = self.server.wait();
    }
}

impl Chat {
    /// Starts the model of the run in `dir` on a free port, with the options
    /// `backend`.
    fn start(dir: &Path, backend: &[&str]) -> Result<Chat, String> {
        let io = |e: std::io::Error| frugl_train::io_message(&e);
        let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .and_then(|l| l.local_addr())
            .map_err(io)?
            .port();
        let output = File::create(dir.join(OUTPUT)).map_err(io)?;
        let server = Command::new(std::env::current_exe().map_err(io)?)
            .args(["serve", "model.frugl", "--load", LEARNED])
            .args(["--tokenizer", tokenizer_of(dir), "--stop-with-stdin"])
            // The page does not say where a server keeps its chats.
            .args(["--disk", "none"])
            .args(["--port", &port.to_string()])
            .args(backend)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(output.try_clone().map_err(io)?)
            .stderr(output)
            .spawn()
            .map_err(io)?;
        let dir = dir.to_path_buf();
        Ok(Chat { server, port, dir })
    }

    /// Why the server ended, if it did.
    fn ended(&mut self) -> Option<String> {
        self.server.try_wait().ok().flatten()?;
        let text = std::fs::read(self.dir.join(OUTPUT)).unwrap_or_default();
        Some(match error_of(&String::from_utf8_lossy(&text)) {
            Some(e) => {
                changed(&self.dir, &e).unwrap_or_else(|| format!("The model did not start: {e}"))
            }
            None => "The model stopped. Ask again to start it.".into(),
        })
    }
}

/// The name of the tokenizer of the run in `dir`.
fn tokenizer_of(dir: &Path) -> &'static str {
    names::name_of(|f| dir.join(f).exists(), names::TOKENIZER)
}

/// The error of a command that read the model of the run in `dir` in words
/// for the page, if it comes from a change in that folder.
pub fn changed(dir: &Path, error: &str) -> Option<String> {
    if error.contains("trained on other weights") {
        let text = "The model in the folder of this run is not the model that it started from. \
                    What it learned works only with that one. Put its files back or train again.";
        return Some(text.into());
    }
    let weights = hub::weight_files(dir).unwrap_or_else(|_| vec!["model.safetensors".into()]);
    let files = ["model.frugl", LEARNED, tokenizer_of(dir)].map(String::from);
    let files = [files.to_vec(), weights].concat();
    let gone = files.iter().find(|f| !dir.join(f).exists())?;
    Some(format!(
        "The folder of this run has no {gone} any more and the model needs it. Put the file \
         back or train again."
    ))
}

/// The answer of the model, as `frugl serve` streams it.
pub struct Reply {
    start: Vec<u8>,
    rest: TcpStream,
}

impl Reply {
    /// Passes the answer on as it comes.
    pub fn send(mut self, conn: &mut TcpStream) -> std::io::Result<()> {
        let _ = conn.set_nodelay(true);
        conn.write_all(&self.start)?;
        std::io::copy(&mut self.rest, conn).map(|_| ())
    }
}

/// Asks the model of the run on the page. `body` has the messages so far,
/// the last one from the user.
pub fn ask(app: &App, body: &[u8]) -> Result<Reply, HttpError> {
    let mut messages = messages(body)?;
    let failed = |e: String| HttpError::new(500, e);
    let (port, system, fills) = server(app)?;
    if let Some(text) = system {
        messages.insert(0, message("system", &text));
    }
    // A cell gets the most likely value and the same one each time.
    let exact = if fills { r#","temperature":0"# } else { "" };
    let body = format!(
        r#"{{"messages":[{}],"stream":true,"max_tokens":{TOKENS}{exact}}}"#,
        messages.join(",")
    );
    let mut start = vec![0; 4096];
    let mut answer = || -> std::io::Result<TcpStream> {
        let mut conn = TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
        write!(
            conn,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        )?;
        // The first bytes come once the model is loaded.
        let n = conn.read(&mut start)?;
        start.truncate(n);
        Ok(conn)
    };
    match answer() {
        Ok(rest) if !start.is_empty() => Ok(Reply { start, rest }),
        _ => {
            // It listens before it loads the model, which may fail.
            std::thread::sleep(Duration::from_millis(200));
            let ended = app.lock().chat.as_mut().and_then(Chat::ended);
            Err(failed(ended.unwrap_or_else(|| {
                "The model gave no answer. Ask again.".into()
            })))
        }
    }
}

/// The port of the model's server, once it listens, and the system message
/// of the examples, and whether it learned to fill in a column. Starts the
/// server if there is none.
fn server(app: &App) -> Result<(u16, Option<String>, bool), HttpError> {
    let busy = |e: &str| HttpError::new(409, e.into());
    let mut started = false;
    loop {
        {
            let mut state = app.lock();
            let state = &mut *state;
            let run = match &state.run {
                Some(run) if run.saving() => {
                    return Err(busy(
                        "The model is being saved. Talk to it when that is done.",
                    ));
                }
                Some(run) if run.phase == Phase::Done => run,
                Some(run) if run.active() => {
                    return Err(busy("A model trains now. Talk to it when it is done."));
                }
                _ => return Err(busy("Train a model first.")),
            };
            let chat = match &mut state.chat {
                Some(chat) if chat.dir == run.dir => chat,
                chat => {
                    // The old one leaves the memory first.
                    *chat = None;
                    started = true;
                    let new =
                        Chat::start(&run.dir, app.backend()).map_err(|e| HttpError::new(500, e))?;
                    chat.insert(new)
                }
            };
            if let Some(why) = chat.ended() {
                state.chat = None;
                // One that ended earlier gets a second chance.
                if !started {
                    continue;
                }
                return Err(HttpError::new(500, why));
            }
            if TcpStream::connect((Ipv4Addr::LOCALHOST, chat.port)).is_ok() {
                let system = run.system.then(|| system_message(&run.dir));
                return Ok((chat.port, system.transpose()?, !run.asks.is_empty()));
            }
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The system message of the examples of the run in `dir`. The model learned
/// with it, so without it the answers would be worse for no visible reason.
fn system_message(dir: &Path) -> Result<String, HttpError> {
    let path = dir.join(SYSTEM);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        let e = crate::file_error(&path, &e);
        let text = format!(
            "The model learned with the system message in {SYSTEM} and cannot answer without it. \
             Put the file back or train again. {e}"
        );
        HttpError::new(500, text)
    })?;
    Ok(text.trim_end_matches('\n').to_string())
}

/// The messages in the JSON `body` of the page, each as JSON. Only the user
/// and the model talk here.
fn messages(body: &[u8]) -> Result<Vec<String>, HttpError> {
    let bad = || HttpError::new(400, "there is no message to answer".into());
    let body = Json::parse(body).map_err(|_| bad())?;
    let Some(Json::Arr(list)) = body.get("messages") else {
        return Err(bad());
    };
    let mut last = "";
    let messages = (list.iter())
        .map(|m| {
            let text = |name| m.get(name).and_then(Json::as_str);
            last = text("role").filter(|r| ["user", "assistant"].contains(r))?;
            Some(message(last, text("content")?))
        })
        .collect::<Option<Vec<_>>>();
    messages.filter(|_| last == "user").ok_or_else(bad)
}

fn message(role: &str, text: &str) -> String {
    format!(r#"{{"role":"{role}","content":{}}}"#, quote(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_user_and_the_model_talk() {
        let of = |body: &str| messages(body.as_bytes()).map_err(|e| e.status);
        assert_eq!(
            of(r#"{"messages": [{"role": "user", "content": "a \"b\""}]}"#),
            Ok(vec![r#"{"role":"user","content":"a \"b\""}"#.into()])
        );
        let reply = r#"{"role": "assistant", "content": "b"}"#;
        for bad in [
            "",
            "{}",
            r#"{"messages": []}"#,
            r#"{"messages": [{"role": "user"}]}"#,
            r#"{"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "x"}]}"#,
            &format!(r#"{{"messages": [{reply}]}}"#),
        ] {
            assert_eq!(of(bad), Err(400), "{bad}");
        }
    }

    /// A lost system message is an error and not an answer without it.
    #[test]
    fn a_missing_system_message_is_named() {
        let dir = frugl_codegen_c::new_temp_dir("app-system").unwrap();
        let read = || system_message(&dir).map_err(|e| (e.status, e.message));
        let (status, text) = read().unwrap_err();
        assert_eq!(status, 500);
        assert!(text.contains("Put the file back"), "{text}");
        std::fs::write(dir.join(SYSTEM), "Be kind.\nBe brief.\n").unwrap();
        assert_eq!(read(), Ok("Be kind.\nBe brief.".to_string()));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
