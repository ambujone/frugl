//! `frugl train --host` and `--join`: the way between two computers that
//! train one model.
//!
//! The one that hosts opens a port and makes a code of 128 random bits, which
//! its user gives to the other one. Nothing listens without `--host`, and the
//! port closes as soon as one computer has joined, so the code works once.
//!
//! Both prove that they know the code, over numbers that each drew for this
//! connection, and neither sends the code. HMAC-SHA256 (RFC 2104) with it
//! gives a key to encrypt and one to sign for each direction. A record is
//! encrypted with SHA-256 over the key, the number of the record and a
//! counter, and signed with its number and length. So somebody else in the
//! network can neither join nor read a gradient nor change one. A record that
//! was changed, left out or repeated ends the link, and then each computer
//! goes on alone. Whoever learns the code can read what was recorded with it.

use crate::sha256::Sha256;
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, channel, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The most bytes of a message in one record.
const RECORD: usize = 64 << 10;

/// The bytes of a signature.
const TAG: usize = 32;

/// How long both have to prove that they know the code.
const HELLO: Duration = Duration::from_secs(5);

/// The connections that may try to at once. One more ends the oldest, so
/// that those who say nothing do not keep out the one who knows the code.
const GUESTS: usize = 16;

/// How often a computer that computes says that it is there.
const ALIVE: Duration = Duration::from_secs(2);

/// How long a record may take before the other computer counts as gone.
const GONE: Duration = Duration::from_secs(20);

/// How long the end of a run waits until the other computer has read it all.
const CLOSE: Duration = Duration::from_secs(5);

/// The most bytes of a message. The gradients of a LoRA take some MB.
const MOST: usize = 1 << 34;

type Key = [u8; 32];

fn sha(parts: &[&[u8]]) -> Key {
    let mut h = Sha256::new();
    parts.iter().for_each(|p| h.update(p));
    h.bytes()
}

/// HMAC-SHA256 of `parts` in a row.
fn hmac(key: &[u8], parts: &[&[u8]]) -> Key {
    let mut block = [0; 64];
    match key.len() {
        0..=64 => block[..key.len()].copy_from_slice(key),
        _ => block[..32].copy_from_slice(&sha(&[key])),
    }
    let inner = sha(&[&[&block.map(|b| b ^ 0x36)[..]], parts].concat());
    sha(&[&block.map(|b| b ^ 0x5c), &inner])
}

/// Whether two signatures are the same, in a time that does not tell where
/// they differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// One direction of a link.
struct Way {
    encrypt: Key,
    sign: Key,
    /// The number of the next record.
    at: u64,
}

impl Way {
    /// Encrypts or decrypts `bytes` of the next record.
    fn mask(&self, bytes: &mut [u8]) {
        for (i, block) in bytes.chunks_mut(32).enumerate() {
            let mask = sha(&[
                &self.encrypt,
                &self.at.to_le_bytes(),
                &(i as u64).to_le_bytes(),
            ]);
            block.iter_mut().zip(mask).for_each(|(b, m)| *b ^= m);
        }
    }

    fn tag(&self, head: &[u8], body: &[u8]) -> Key {
        hmac(&self.sign, &[&self.at.to_le_bytes(), head, body])
    }

    /// The next record: its length, `last` and `part` encrypted and the
    /// signature.
    fn seal(&mut self, last: bool, part: &[u8]) -> Vec<u8> {
        let len = part.len() + 1;
        let mut out = Vec::with_capacity(4 + len + TAG);
        out.extend((len as u32).to_le_bytes());
        out.push(last.into());
        out.extend(part);
        self.mask(&mut out[4..]);
        let tag = self.tag(&out[..4], &out[4..]);
        out.extend(tag);
        self.at += 1;
        out
    }

    /// Reads the next record: whether it ends a message and its part of it.
    fn open(&mut self, conn: &mut TcpStream) -> Result<(bool, Vec<u8>), String> {
        let end = Instant::now() + GONE;
        let mut head = [0; 4];
        fill(conn, &mut head, end)?;
        let len = u32::from_le_bytes(head) as usize;
        let broken = "a message was changed on its way";
        if !(1..=RECORD + 1).contains(&len) {
            return Err(broken.into());
        }
        let mut body = vec![0; len + TAG];
        fill(conn, &mut body, end)?;
        let tag = body.split_off(len);
        if !same(&tag, &self.tag(&head, &body)) {
            return Err(broken.into());
        }
        self.mask(&mut body);
        self.at += 1;
        let part = body.split_off(1);
        Ok((body[0] == 1, part))
    }
}

/// Reads all of `bytes` before `end`.
fn fill(conn: &mut TcpStream, mut bytes: &mut [u8], end: Instant) -> Result<(), String> {
    while !bytes.is_empty() {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("it did not answer in time".into());
        }
        let got = conn
            .set_read_timeout(Some(left))
            .and_then(|()| conn.read(bytes));
        match got {
            Ok(0) => return Err("it closed the connection".into()),
            Ok(n) => bytes = &mut bytes[n..],
            Err(e) => match e.kind() {
                ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut => {}
                _ => return Err(frugl_train::io_message(&e)),
            },
        }
    }
    Ok(())
}

/// Proves to the other end of `conn` that this one knows `code`, has it prove
/// the same and gives the ways to it and from it.
fn meet(conn: &mut TcpStream, code: &str, hosts: bool) -> Result<[Way; 2], String> {
    let end = Instant::now() + HELLO;
    let io = |e: std::io::Error| frugl_train::io_message(&e);
    conn.set_nonblocking(false).map_err(io)?;
    conn.set_nodelay(true).map_err(io)?;
    conn.set_write_timeout(Some(HELLO)).map_err(io)?;
    let own = crate::app::random_bits()?;
    let own = sha(&[&own]);
    let mut other = [0; 32];
    let wrong = "its code is another one";
    let proof = |by: &[u8], [host, guest]: [&Key; 2]| hmac(code.as_bytes(), &[by, host, guest]);
    // The one that joins speaks first and the host proves the code first.
    let both = if hosts {
        fill(conn, &mut other, end)?;
        let both = [&own, &other];
        let hello = [own, proof(b"host", both)].concat();
        conn.write_all(&hello).map_err(io)?;
        let mut got = [0; TAG];
        fill(conn, &mut got, end)?;
        if !same(&got, &proof(b"guest", both)) {
            return Err(wrong.into());
        }
        both
    } else {
        conn.write_all(&own).map_err(io)?;
        fill(conn, &mut other, end)?;
        let mut got = [0; TAG];
        fill(conn, &mut got, end)?;
        let both = [&other, &own];
        if !same(&got, &proof(b"host", both)) {
            return Err(wrong.into());
        }
        conn.write_all(&proof(b"guest", both)).map_err(io)?;
        both
    };
    let way = |encrypt: &[u8], sign: &[u8]| Way {
        encrypt: proof(encrypt, both),
        sign: proof(sign, both),
        at: 0,
    };
    let from_host = way(b"host encrypts", b"host signs");
    let from_guest = way(b"guest encrypts", b"guest signs");
    Ok(match hosts {
        true => [from_host, from_guest],
        false => [from_guest, from_host],
    })
}

/// A link to the other computer. A thread sends and says between messages
/// that this computer is there. Another one reads all the time, so that a
/// computer that is done sooner can send while this one computes.
pub struct Wire {
    out: Mutex<Option<Sender<Vec<u8>>>>,
    messages: Mutex<Receiver<Result<Vec<u8>, String>>>,
    conn: TcpStream,
    sends: Option<JoinHandle<()>>,
    /// Ends when the other computer has closed its side.
    closed: Mutex<Receiver<()>>,
}

impl Wire {
    fn new(conn: TcpStream, [to, from]: [Way; 2]) -> Result<Wire, String> {
        let io = |e: std::io::Error| frugl_train::io_message(&e);
        conn.set_write_timeout(Some(GONE)).map_err(io)?;
        let (out, queue) = channel();
        let (read, messages) = sync_channel(2);
        let (open, closed) = channel();
        let writes = conn.try_clone().map_err(io)?;
        let reads = conn.try_clone().map_err(io)?;
        std::thread::spawn(move || {
            let _open = open;
            read_all(reads, from, &read);
        });
        Ok(Wire {
            out: Mutex::new(Some(out)),
            messages: Mutex::new(messages),
            conn,
            sends: Some(std::thread::spawn(move || send_all(writes, to, &queue))),
            closed: Mutex::new(closed),
        })
    }
}

/// Sends the messages of `queue` until it ends or the connection does.
fn send_all(mut conn: TcpStream, mut to: Way, queue: &Receiver<Vec<u8>>) {
    loop {
        let sent = match queue.recv_timeout(ALIVE) {
            Ok(message) => {
                let n = message.chunks(RECORD).len();
                let mut parts = message.chunks(RECORD).enumerate();
                parts.try_for_each(|(i, p)| conn.write_all(&to.seal(i + 1 == n, p)))
            }
            // A part with nothing in it.
            Err(RecvTimeoutError::Timeout) => conn.write_all(&to.seal(false, &[])),
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if sent.is_err() {
            break;
        }
    }
    let _ = conn.shutdown(Shutdown::Write);
}

/// Gives the messages that come to `out`, and last why no more do.
fn read_all(mut conn: TcpStream, mut from: Way, out: &SyncSender<Result<Vec<u8>, String>>) {
    let mut message = Vec::new();
    loop {
        match from.open(&mut conn) {
            Ok((last, part)) if message.len() + part.len() <= MOST => {
                message.extend(part);
                if last && out.send(Ok(std::mem::take(&mut message))).is_err() {
                    // The run ended. The rest is read so that the other one
                    // can end too.
                    continue;
                }
            }
            Ok(_) => {
                let _ = out.send(Err("a message is too long".into()));
                return;
            }
            Err(e) => {
                let _ = out.send(Err(e));
                return;
            }
        }
    }
}

impl frugl_train::Link for Wire {
    fn send(&self, message: Vec<u8>) {
        if let Some(out) = &*self.out.lock().unwrap() {
            // If the thread has ended the connection has too.
            let _ = out.send(message);
        }
    }

    fn recv(&self, most: usize) -> Result<Vec<u8>, String> {
        let messages = self.messages.lock().unwrap();
        let got = messages
            .recv()
            .unwrap_or(Err("the connection ended".into()))?;
        match got.len() <= most {
            true => Ok(got),
            false => Err("a message is too long".into()),
        }
    }

    fn close(&self) {
        self.out.lock().unwrap().take();
    }
}

impl Drop for Wire {
    /// Sends what is left and waits until the other computer has it.
    fn drop(&mut self) {
        self.out.get_mut().unwrap().take();
        if let Some(sends) = self.sends.take() {
            let _ = sends.join();
        }
        let _ = self.closed.get_mut().unwrap().recv_timeout(CLOSE);
        close(&self.conn);
    }
}

/// Ends both sides of `conn`, whoever else holds it. macOS refuses to end both
/// at once if the other computer has closed its side, and then ends none.
fn close(conn: &TcpStream) {
    let _ = conn.shutdown(Shutdown::Write);
    let _ = conn.shutdown(Shutdown::Read);
}

/// The address of this computer in its network. It asks the system which one
/// it would send from and sends nothing.
fn own_address() -> Ipv4Addr {
    let asked = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).and_then(|s| {
        // An address that RFC 5737 keeps for examples.
        s.connect((Ipv4Addr::new(192, 0, 2, 1), 9))?;
        s.local_addr()
    });
    match asked {
        Ok(SocketAddr::V4(a)) if !a.ip().is_unspecified() => *a.ip(),
        _ => Ipv4Addr::LOCALHOST,
    }
}

/// Opens a port, gives `say` the value of `--join` for the other computer and
/// waits until that has joined.
pub fn host(say: impl FnOnce(&str)) -> Result<Wire, String> {
    let bad = |e: std::io::Error| format!("--host: {}", frugl_train::io_message(&e));
    let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)).map_err(bad)?;
    let port = listener.local_addr().map_err(bad)?.port();
    let code = crate::app::new_token()?;
    say(&format!("{}:{port}/{code}", own_address()));
    admit(&listener, &code)
}

/// Waits for a computer that knows `code`. Each connection has a thread and a
/// short time, so one that says nothing or nonsense ends by itself.
fn admit(listener: &TcpListener, code: &str) -> Result<Wire, String> {
    let bad = |e: std::io::Error| format!("--host: {}", frugl_train::io_message(&e));
    listener.set_nonblocking(true).map_err(bad)?;
    let mut guests = VecDeque::new();
    let (joined, waiting) = channel();
    loop {
        let mut wait = Duration::from_millis(20);
        // A connection can end before it is taken, which is no error of the
        // port.
        if let Ok((mut conn, _)) = listener.accept()
            && let Ok(own) = conn.try_clone()
        {
            wait = Duration::ZERO;
            guests.push_back(own);
            if guests.len() > GUESTS
                && let Some(oldest) = guests.pop_front()
            {
                close(&oldest);
            }
            let (joined, code) = (joined.clone(), code.to_string());
            std::thread::spawn(move || match meet(&mut conn, &code, true) {
                Ok(ways) => _ = joined.send((conn, ways)),
                // `guests` has it too, so to drop it does not close it.
                Err(_) => close(&conn),
            });
        }
        if let Ok((conn, ways)) = waiting.recv_timeout(wait) {
            return Wire::new(conn, ways);
        }
    }
}

/// The arguments of a command without the code after --join. It works once, and
/// with it somebody could read what they recorded of the run, so no file and
/// no later command holds it.
pub fn without_code(args: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut joins = false;
    let hide = |a: String| match std::mem::replace(&mut joins, a == "--join") {
        true => "ADDRESS/CODE".into(),
        false => a,
    };
    args.into_iter().map(hide).collect()
}

/// Connects to the first of `addresses` that answers. A name often has an
/// IPv6 address before the IPv4 one, where the host listens.
fn connect(addresses: &[SocketAddr]) -> Result<TcpStream, String> {
    let mut why = "it has no address".to_string();
    for at in addresses {
        match TcpStream::connect_timeout(at, HELLO) {
            Ok(conn) => return Ok(conn),
            Err(e) => why = frugl_train::io_message(&e),
        }
    }
    Err(why)
}

/// Joins the computer that printed `to`, an address and a code.
pub fn join(to: &str) -> Result<Wire, String> {
    let (address, code) = to.split_once('/').ok_or(
        "--join needs the address and the code that the other computer prints with --host, such \
         as --join 192.168.1.5:50123/0f3a...",
    )?;
    let cannot = |e: String| {
        format!(
            "--join: cannot reach the other computer at {address}: {e}. Both have to be in the \
             same network, and its firewall has to let frugl take connections"
        )
    };
    let io = |e: std::io::Error| cannot(frugl_train::io_message(&e));
    let all: Vec<SocketAddr> = address.to_socket_addrs().map_err(io)?.collect();
    let mut conn = connect(&all).map_err(cannot)?;
    let ways = meet(&mut conn, code, false).map_err(|e| {
        format!(
            "--join: the other computer did not take this one: {e}. A code works for one run, so \
             copy the line that the other one prints now"
        )
    })?;
    Wire::new(conn, ways)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_train::Link;

    const CODE: &str = "0123456789abcdef0123456789abcdef";

    /// A port on this computer and its address.
    fn port() -> (TcpListener, SocketAddr) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let at = listener.local_addr().unwrap();
        (listener, at)
    }

    /// Both ends of a link, the host first, whose bytes go through `relay`
    /// on their way from the one that joins.
    fn linked(relay: impl FnOnce(TcpStream, TcpStream) + Send + 'static) -> [Wire; 2] {
        let ((hosts, to), (between, at)) = (port(), port());
        std::thread::spawn(move || {
            let (guest, _) = between.accept().unwrap();
            let host = TcpStream::connect(to).unwrap();
            let (mut back, mut to_guest) = (host.try_clone().unwrap(), guest.try_clone().unwrap());
            std::thread::spawn(move || {
                let _ = std::io::copy(&mut back, &mut to_guest);
                let _ = to_guest.shutdown(Shutdown::Write);
            });
            relay(guest, host);
        });
        let host = std::thread::spawn(move || admit(&hosts, CODE).unwrap());
        let guest = join(&format!("{at}/{CODE}")).unwrap();
        [host.join().unwrap(), guest]
    }

    fn copy(mut from: TcpStream, mut to: TcpStream) {
        let _ = std::io::copy(&mut from, &mut to);
        let _ = to.shutdown(Shutdown::Write);
    }

    /// Ends both at once, as each waits for the other.
    fn end_both(ends: [Wire; 2]) {
        let ends = ends.map(|e| std::thread::spawn(move || drop(e)));
        ends.into_iter().for_each(|e| e.join().unwrap());
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Test cases 1, 2 and 6 of RFC 4231.
    #[test]
    fn signatures_match_the_standard() {
        let got = |key: &[u8], text: &[u8]| hex(&hmac(key, &[&text[..3], &text[3..]]));
        assert_eq!(
            got(&[0x0b; 20], b"Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            got(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            got(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            ),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    /// Large messages cross at the same time, whole and in order.
    #[test]
    fn messages_arrive_whole() {
        let [host, guest] = linked(copy);
        let sizes = [1, RECORD - 1, RECORD, RECORD + 1, 3_000_000];
        let message = |n: usize, by: usize| (0..n).map(|i| (i * by / 7) as u8).collect::<Vec<u8>>();
        std::thread::scope(|s| {
            for (end, own, other) in [(&host, 3, 5), (&guest, 5, 3)] {
                s.spawn(move || {
                    for n in sizes {
                        end.send(message(n, own));
                        assert!(end.recv(n).unwrap() == message(n, other), "{n} bytes");
                    }
                });
            }
        });
        // What was sent last arrives although its sender ends.
        guest.send(message(3_000_000, 5));
        let last = std::thread::spawn(move || drop(guest));
        assert!(host.recv(3_000_000).unwrap() == message(3_000_000, 5));
        assert_eq!(host.recv(1).unwrap_err(), "it closed the connection");
        drop(host);
        last.join().unwrap();
    }

    /// A message longer than what is waited for ends the link.
    #[test]
    fn a_long_message_is_refused() {
        let [host, guest] = linked(copy);
        guest.send(vec![0; 9]);
        assert_eq!(host.recv(8).unwrap_err(), "a message is too long");
        end_both([host, guest]);
    }

    /// Who does not know the code cannot join, whatever they send, and does
    /// not keep the one who does from it. After that the port is closed.
    #[test]
    fn strangers_do_not_join() {
        let (hosts, at) = port();
        let host = std::thread::spawn(move || {
            let wire = admit(&hosts, CODE);
            drop(hosts);
            wire
        });
        // Some say nothing and stay, more than the port takes.
        let silent: Vec<_> = (0..2 * GUESTS)
            .map(|_| TcpStream::connect(at).unwrap())
            .collect();
        for junk in [
            vec![],
            vec![0; 5],
            vec![0xff; 100_000],
            b"GET / HTTP/1.1\r\n\r\n".repeat(9),
        ] {
            let mut conn = TcpStream::connect(at).unwrap();
            let _ = conn.write_all(&junk);
            let _ = conn.shutdown(Shutdown::Write);
            // The host closes it.
            let _ = conn.read_to_end(&mut Vec::new());
        }
        let e = join(&format!("{at}/{}", CODE.replace('0', "1")))
            .err()
            .unwrap();
        assert!(e.contains("its code is another one"), "{e}");
        assert!(!host.is_finished());
        let guest = join(&format!("{at}/{CODE}")).unwrap();
        let host = host.join().unwrap().unwrap();
        host.send(vec![7]);
        assert_eq!(guest.recv(1).unwrap(), [7]);
        assert!(join(&format!("{at}/{CODE}")).is_err());
        drop(silent);
    }

    /// What a stranger between the two sees holds nothing of a message, and
    /// a message that they change, repeat or leave out ends the link.
    #[test]
    fn a_stranger_between_reads_and_changes_nothing() {
        let text = b"a gradient of the model".repeat(20);
        let record = 4 + 1 + text.len() + TAG;
        let change = |what: usize| {
            move |mut from: TcpStream, mut to: TcpStream| {
                for _ in 0..2 {
                    // A number and then the proof.
                    let mut hello = [0; 32];
                    from.read_exact(&mut hello).unwrap();
                    to.write_all(&hello).unwrap();
                }
                let mut all = vec![0; 2 * record];
                from.read_exact(&mut all).unwrap();
                assert!(!all.windows(8).any(|w| w == b"gradient"));
                // The same message twice does not look the same.
                assert_ne!(all[4..record], all[record + 4..]);
                match what {
                    0 => all.copy_within(..record, record),
                    1 => _ = all.drain(..record),
                    // A byte of the length, the text or the signature.
                    at => all[at - 2] ^= 1,
                }
                let _ = to.write_all(&all);
                copy(from, to);
            }
        };
        for what in [0, 1, 2, 4, 5, 6, 7, 100, record - 1, record + 1] {
            let [host, guest] = linked(change(what));
            guest.send(text.clone());
            guest.send(text.clone());
            let got: Vec<_> = (0..2).map(|_| host.recv(text.len())).collect();
            assert!(got.iter().any(Result::is_err), "{what}");
            assert!(got.iter().flatten().all(|m| *m == text), "{what}");
            end_both([host, guest]);
        }
    }

    /// A name can have an address where nobody listens before the right one.
    #[test]
    fn each_address_of_a_name_is_tried() {
        let (dead, closed) = port();
        drop(dead);
        let (_host, open) = port();
        let conn = connect(&[closed, open]).unwrap();
        assert_eq!(conn.peer_addr().unwrap(), open);
        assert!(connect(&[closed]).is_err());
        assert_eq!(connect(&[]).unwrap_err(), "it has no address");
    }

    #[test]
    fn a_wrong_address_says_what_to_write() {
        let e = join("192.168.1.5:50123").err().unwrap();
        assert!(e.contains("--join needs the address and the code"), "{e}");
        let (listener, at) = port();
        drop(listener);
        let e = join(&format!("{at}/{CODE}")).err().unwrap();
        assert!(e.contains("cannot reach the other computer at"), "{e}");
    }
}
