//! Reading HTTP/1.1 requests and writing responses, for the servers on
//! 127.0.0.1.

use std::io::{BufRead, BufReader, Read as _, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// The most bytes of a request's line and headers, and of its body.
const MAX_HEAD: usize = 64 << 10;
pub const MAX_BODY: usize = 32 << 20;

/// An HTTP request.
#[derive(Debug, PartialEq)]
pub struct Request {
    pub method: String,
    /// The path, without a query.
    pub path: String,
    /// The names, in lower case, and the values of the headers.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Whether it is HTTP/1.0, whose clients know no interim responses.
    pub old: bool,
}

impl Request {
    /// The value of the header `name`, given in lower case, if the request
    /// has it just once.
    pub fn header(&self, name: &str) -> Option<&str> {
        let mut values = self.headers.iter().filter(|h| h.0 == name);
        match (values.next(), values.next()) {
            (Some(h), None) => Some(&h.1),
            _ => None,
        }
    }

    /// What says that the request was not meant for a server of this
    /// computer or that a page of another website than the one on `port`
    /// sent it, if anything does. The name in `Host` is enough to stop a
    /// website whose name was pointed at this computer, so any port is ours
    /// there, as a forwarded one is. A program sends no `Origin`, so only a
    /// wrong one counts. `more` are other names that a program may call this
    /// computer by. A page of such a name is still another website.
    pub fn foreign(&self, port: u16, more: &[&str]) -> Option<Foreign> {
        let names = ["127.0.0.1", "localhost", "[::1]"];
        let named = |host: &str| {
            let name = match host.rsplit_once(':') {
                // The colons of [::1] are not before a port.
                _ if host.ends_with(']') => host,
                Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
                Some(_) => return false,
                None => host,
            };
            (names.iter().chain(more)).any(|n| n.eq_ignore_ascii_case(name))
        };
        let ours = |host: &str| {
            names.iter().any(|name| {
                // Clients leave out port 80, the one of http.
                host.eq_ignore_ascii_case(&format!("{name}:{port}"))
                    || port == 80 && host.eq_ignore_ascii_case(name)
            })
        };
        if !self.header("host").is_some_and(named) {
            return Some(Foreign::Host);
        }
        let mut origins = self.headers.iter().filter(|h| h.0 == "origin");
        let own = origins.all(|(_, origin)| {
            (origin.split_once("://"))
                .is_some_and(|(scheme, host)| scheme.eq_ignore_ascii_case("http") && ours(host))
        });
        (!own).then_some(Foreign::Origin)
    }
}

/// Why a request is not one for a server of this computer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Foreign {
    /// It names another host, as one from a website whose name was pointed
    /// at this computer does, or it does not name just one.
    Host,
    /// A page of another website sent it.
    Origin,
}

/// Why a request could not be read, with the status to answer.
#[derive(Debug, PartialEq)]
pub struct HttpError {
    pub status: u16,
    pub message: String,
}

impl HttpError {
    pub fn new(status: u16, message: String) -> HttpError {
        HttpError { status, message }
    }

    /// The error `e` of reading `what`.
    fn reading(what: &str, e: &std::io::Error) -> HttpError {
        use std::io::ErrorKind::{TimedOut, WouldBlock};
        match e.kind() {
            // The clock of the connection gives one or the other.
            TimedOut | WouldBlock => {
                HttpError::new(408, format!("{what} did not come in time: send it again"))
            }
            _ => HttpError::new(400, format!("reading {what}: {e}")),
        }
    }
}

/// Passes each connection of `conns` to `start`, which starts a thread for
/// it. With too many at once the system gives no more files or threads.
/// Then a connection waits or closes and the server stays.
pub fn accept_each<T>(
    conns: impl Iterator<Item = std::io::Result<T>>,
    mut start: impl FnMut(T) -> std::io::Result<()>,
) {
    for conn in conns {
        if conn.and_then(&mut start).is_err() {
            // The next try would fail as fast and keep a core busy.
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

/// Reads one request from `conn`: its line, its headers and a body of
/// `Content-Length` bytes. Says to go on first if the client expects it.
pub fn read_request<S: std::io::Read + Write>(conn: &mut S) -> Result<Request, HttpError> {
    read_request_if(conn, |_| Ok(()))
}

/// As [`read_request`], but `admit` gets the length of a body before any of it
/// is read and can refuse it.
pub fn read_request_if<S: std::io::Read + Write>(
    conn: &mut S,
    admit: impl FnOnce(usize) -> Result<(), HttpError>,
) -> Result<Request, HttpError> {
    let mut r = BufReader::new(&mut *conn);
    let mut head = Vec::new();
    loop {
        let start = head.len();
        let n = (&mut r)
            .take((MAX_HEAD + 1 - head.len()) as u64)
            .read_until(b'\n', &mut head)
            .map_err(|e| HttpError::reading("the request", &e))?;
        if head.len() > MAX_HEAD {
            return Err(HttpError::new(
                431,
                "the request's headers are too long".into(),
            ));
        }
        if n == 0 {
            return Err(HttpError::new(400, "the request ended early".into()));
        }
        if matches!(&head[start..], b"\r\n" | b"\n") {
            break;
        }
    }
    let (mut request, length, expect) = parse_head(&head)?;
    let body = &mut request.body;
    if length > 0 {
        admit(length)?;
        if expect {
            let w = r.get_mut();
            let _ = w
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
                .and_then(|_| w.flush());
        }
        // Its pages take memory as they are written, so with what comes and not
        // with what the client says.
        body.reserve_exact(length);
        r.take(length as u64)
            .read_to_end(body)
            .map_err(|e| HttpError::reading("the request's body", &e))?;
        if body.len() < length {
            return Err(HttpError::new(400, "the request's body ended early".into()));
        }
    }
    Ok(request)
}

/// Reads for up to two seconds what the client still sends after an answer
/// to a request that was not read whole. To close the connection before
/// that would reset it, and most clients then lose the answer.
pub fn read_rest(conn: &TcpStream) {
    let start = Instant::now();
    let _ = conn.shutdown(std::net::Shutdown::Write);
    let _ = conn.set_read_timeout(Some(Duration::from_millis(500)));
    let mut part = [0; 1 << 16];
    while start.elapsed() < Duration::from_secs(2)
        && matches!((&*conn).read(&mut part), Ok(n) if n > 0)
    {}
}

/// `path` with each `%` and two hex digits as the byte that they stand for.
pub fn unescaped(path: &str) -> String {
    let (mut out, mut rest) = (Vec::new(), path.as_bytes());
    while let [first, more @ ..] = rest {
        let byte = more.get(..2).filter(|_| *first == b'%');
        let byte = byte.and_then(|h| std::str::from_utf8(h).ok());
        match byte.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(byte) => {
                out.push(byte);
                rest = &more[2..];
            }
            None => {
                out.push(*first);
                rest = more;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The request without its body, the length of the body and whether the
/// client waits to be told to send it, from the request line and headers
/// `head`.
fn parse_head(head: &[u8]) -> Result<(Request, usize, bool), HttpError> {
    let bad = |m: &str| HttpError::new(400, m.to_string());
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
    let mut headers = Vec::new();
    for line in lines.take_while(|l| !l.is_empty()) {
        let Some((name, value)) = line.split_once(':') else {
            return Err(bad("a header without a `:`"));
        };
        let (name, value) = (name.trim().to_ascii_lowercase(), value.trim());
        match name.as_str() {
            "content-length" => {
                let n: usize = value.parse().map_err(|_| bad("a bad Content-Length"))?;
                if length.is_some_and(|l| l != n) {
                    return Err(bad("two different Content-Lengths"));
                }
                length = Some(n);
            }
            "transfer-encoding" if !value.eq_ignore_ascii_case("identity") => {
                return Err(HttpError::new(
                    411,
                    "frugl reads a body of Content-Length bytes, not a chunked one".into(),
                ));
            }
            "expect" => expect = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
        headers.push((name, value.to_string()));
    }
    let length = length.unwrap_or(0);
    if length > MAX_BODY {
        return Err(HttpError::new(
            413,
            format!("the body is longer than {MAX_BODY} bytes"),
        ));
    }
    let request = Request {
        method: method.to_string(),
        path: path.to_string(),
        headers,
        body: Vec::new(),
        old: version == "HTTP/1.0",
    };
    Ok((request, length, expect))
}

/// Writes a whole JSON response, after which the connection closes.
pub fn respond(conn: &mut impl Write, status: u16, body: &str) -> std::io::Result<()> {
    respond_as(conn, status, "Content-Type: application/json\r\n", body)
}

/// As [`respond`], with the `headers` that say what `body` is, each ended
/// by a newline.
pub fn respond_as(
    conn: &mut impl Write,
    status: u16,
    headers: &str,
    body: impl AsRef<[u8]>,
) -> std::io::Result<()> {
    let body = body.as_ref();
    write!(
        conn,
        "HTTP/1.1 {status} {}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    )?;
    conn.write_all(body)?;
    conn.flush()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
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

    fn read(input: &str) -> (Result<Request, HttpError>, String) {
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
            headers: vec![
                ("host".into(), "a".into()),
                ("content-length".into(), "4".into()),
            ],
            body: b"abcd".to_vec(),
            old: false,
        };
        assert_eq!(r, Ok(want));
        let (r, _) = read("GET /v1/models HTTP/1.0\r\n\r\n");
        assert!(r.unwrap().old);
        assert_eq!(out, "");
        // curl asks to be told to go on before it sends a long body.
        let (r, out) =
            read("POST / HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\nhi");
        assert_eq!(r.unwrap().body, b"hi");
        assert_eq!(out, "HTTP/1.1 100 Continue\r\n\r\n");
        // Bare newlines end lines too, and a GET has no body.
        let (r, _) = read("GET /v1/models HTTP/1.0\nAccept: */*\n\n");
        assert_eq!(r.unwrap().path, "/v1/models");
        // A header that comes twice has no value that can be trusted.
        let (r, _) = read("GET / HTTP/1.1\r\nHOST: a\r\nX: 1\r\nx: 2\r\n\r\n");
        let r = r.unwrap();
        assert_eq!((r.header("host"), r.header("x")), (Some("a"), None));
    }

    /// A client that says it sends 32 MB and sends none takes no memory.
    #[test]
    fn a_body_takes_memory_as_it_comes() {
        struct Idle(&'static [u8], usize);
        impl std::io::Read for Idle {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.1 = self.1.max(buf.len());
                self.0.read(buf)
            }
        }
        impl Write for Idle {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut conn = Idle(b"POST / HTTP/1.1\r\nContent-Length: 33554432\r\n\r\n", 0);
        let e = read_request(&mut conn).unwrap_err();
        assert_eq!(e.message, "the request's body ended early");
        assert!(conn.1 < 1 << 20, "asked for {} bytes at once", conn.1);
    }

    /// A body that stops coming is refused in words that a person can read.
    #[test]
    fn a_body_that_stops_is_late() {
        struct Stops(&'static [u8]);
        impl std::io::Read for Stops {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                match self.0.read(buf)? {
                    0 => Err(std::io::ErrorKind::WouldBlock.into()),
                    n => Ok(n),
                }
            }
        }
        impl Write for Stops {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut conn = Stops(b"POST / HTTP/1.1\r\nContent-Length: 9\r\n\r\nabc");
        let e = read_request(&mut conn).unwrap_err();
        let want = "the request's body did not come in time: send it again";
        assert_eq!((e.status, &e.message[..]), (408, want));
    }

    #[test]
    fn a_failed_connection_does_not_stop_the_server() {
        let full = || std::io::Error::other("full");
        let mut started = Vec::new();
        let before = std::time::Instant::now();
        accept_each([Err(full()), Ok(1), Ok(2), Ok(3)].into_iter(), |c| {
            started.push(c);
            if c == 1 { Err(full()) } else { Ok(()) }
        });
        assert_eq!(started, [1, 2, 3]);
        assert!(before.elapsed().as_millis() >= 20);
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

    /// Only a request that names this computer and comes from no other
    /// website is ours.
    #[test]
    fn tells_a_request_from_elsewhere() {
        let foreign = |headers: &str, port: u16| {
            let (r, _) = read(&format!("GET / HTTP/1.1\r\n{headers}\r\n"));
            r.unwrap().foreign(port, &["host.docker.internal"])
        };
        for host in ["127.0.0.1", "localhost", "[::1]", "LocalHost"] {
            let own = format!("HOST: {host}:8080\r\n");
            assert_eq!(foreign(&own, 8080), None, "{host}");
            // A forwarded port.
            assert_eq!(foreign(&own, 9000), None, "{host}");
            let page = format!("{own}Origin: http://{host}:8080\r\n");
            assert_eq!(foreign(&page, 8080), None, "{host}");
            // Clients leave out the port of http.
            let bare = format!("Host: {host}\r\nOrigin: HTTP://{host}\r\n");
            assert_eq!(foreign(&bare, 80), None, "{host}");
            assert_eq!(foreign(&bare, 8080), Some(Foreign::Origin), "{host}");
        }
        // What Open WebUI sends from a Docker container. A page of that name
        // is still another website.
        let docker = "Host: host.docker.internal:8080\r\nAuthorization: Bearer none\r\n";
        assert_eq!(foreign(docker, 8080), None);
        let page = format!("{docker}Origin: http://host.docker.internal:8080\r\n");
        assert_eq!(foreign(&page, 8080), Some(Foreign::Origin));
        // A server that does not give the name refuses it.
        let (r, _) = read(&format!("GET / HTTP/1.1\r\n{docker}\r\n"));
        assert_eq!(r.unwrap().foreign(8080, &[]), Some(Foreign::Host));
        let own = "Host: 127.0.0.1:8080\r\n";
        for bad in [
            "",
            "Host: host.docker.internal.evil.example:8080\r\n",
            "Host:\r\n",
            "Host: evil.example:8080\r\n",
            "Host: localhost.evil.example:8080\r\n",
            "Host: evil.example@localhost:8080\r\n",
            "Host: 127.0.0.1:8080, evil.example\r\n",
            "Host: localhost:x\r\n",
            "Host: [::1]evil\r\n",
            "Host: ::1:8080\r\n",
            "Host: 127.0.0.1:8080\r\nhost: evil.example\r\n",
            "Host: 127.0.0.1:8080\r\nHost: 127.0.0.1:8080\r\n",
        ] {
            assert_eq!(foreign(bad, 8080), Some(Foreign::Host), "{bad}");
        }
        for bad in [
            "Origin:\r\n",
            "Origin: null\r\n",
            "Origin: http://evil.example\r\n",
            "Origin: https://127.0.0.1:8080\r\n",
            "Origin: http://127.0.0.1:3000\r\n",
            "Origin: http://127.0.0.1:8080\r\norigin: http://evil.example\r\n",
        ] {
            let headers = format!("{own}{bad}");
            assert_eq!(foreign(&headers, 8080), Some(Foreign::Origin), "{bad}");
        }
    }
}
