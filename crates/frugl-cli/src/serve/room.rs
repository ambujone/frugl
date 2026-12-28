//! What `frugl serve` takes besides the model: a fixed amount, so that the
//! memory of the server is known before it starts.
//!
//! A connection waits until there is a place for it and a request until there is
//! room for its body. Until then its bytes stay with the client. A request
//! that finds no room in time, or that could never have any, is refused.

use crate::http::MAX_BODY;
use frugl_train::Guide;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The connections that are open at once. More wait to be accepted.
pub const CONNECTIONS: usize = 256;

/// The bytes that a connection takes: its stack, the headers of its request and
/// the parts of its reply.
const CONNECTION: usize = 128 << 10;

/// How many times a request is there while it is read: its body, the values in
/// it, the arguments of its tool calls once more and what all become.
const TIMES: usize = 4;

/// The bytes of a JSON value besides its text. Every value but the first
/// follows one of `[`, `{`, `,` and `:`.
const VALUE: usize = 160;

/// The bytes of a text for each token of the context that finding its tokens
/// always has memory for. A longer one takes it from the room of the requests.
const TEXT: usize = 64;

/// The bytes of a part of a reply that waits for its client, besides its log
/// probabilities.
const PART: usize = 300;

/// The bytes of a log probability, as numbers and as JSON.
const LOGPROB: usize = 200;

/// The program and its libraries, and a token in the tokenizer and in what
/// keeps a reply to a schema. Measured on x86-64 Linux for tokenizers of 49,152
/// to 262,144 tokens.
const PROGRAM: usize = 24 << 20;
const TOKEN: usize = 256;

/// The bytes that finding the tokens takes for each byte of a text that is one
/// word, as all of it is for Gemma's tokenizer.
const ENCODING: usize = 32;

/// How many times the text of a reply is there when its last part is written:
/// what the reply keeps of it, the four events of the Responses API that repeat
/// it and the pieces of the last of them.
const LAST: usize = 12;

/// The most bytes that a body has.
pub fn longest(pictures: bool) -> usize {
    if pictures { MAX_BODY } else { 10 << 20 }
}

/// The bytes that the requests that wait or run take together: at least one of
/// the longest with 19,000 values, or `rows` replies of `context` tokens with
/// the most log probabilities.
pub fn requests(context: usize, rows: usize, pictures: bool) -> usize {
    let probs = Some(super::MAX_TOP_LOGPROBS as usize);
    let read = body(longest(pictures)) + (3 << 20);
    read.max(rows * reply(context, probs))
}

/// The bytes that the server takes besides the model and the copies of its
/// caches: the program, a tokenizer of `tokens` tokens, the connections and
/// their requests, what `rows` replies take while they are written, and the
/// schema or the tools of the last request and those that are read, which are
/// of one request at a time.
pub fn server(tokens: usize, context: usize, rows: usize, pictures: bool) -> u64 {
    let logits = (rows + 4) * tokens * size_of::<f64>();
    let guides = (rows + 1) * Guide::MOST + 3 * Guide::LARGEST;
    let text = context * TEXT * ENCODING;
    let waiting = CONNECTIONS * CONNECTION + requests(context, rows, pictures);
    (PROGRAM + tokens * TOKEN + logits + guides + text + waiting) as u64
}

/// The bytes to take for a body of `length` bytes before it is read.
pub fn body(length: usize) -> usize {
    TIMES * length
}

/// The bytes that the values in `body` take besides their text. The arguments
/// of a tool call are JSON in a string, so their values may be escaped.
pub fn values(body: &[u8]) -> usize {
    let one = |b: u8| matches!(b, b'[' | b'{' | b',' | b':');
    let escaped = |c: &[u8]| {
        let hex = std::str::from_utf8(&c[4..]).ok();
        c.starts_with(b"\\u00")
            && hex
                .and_then(|h| u8::from_str_radix(h, 16).ok())
                .is_some_and(one)
    };
    let plain = body.iter().filter(|b| one(**b)).count();
    VALUE * (plain + body.windows(6).filter(|c| escaped(c)).count())
}

/// The bytes to take to find the tokens of a text of `length` bytes, more than
/// what is there for any `context`.
pub fn encoding(length: usize, context: usize) -> usize {
    ENCODING * length.saturating_sub(context * TEXT)
}

/// The bytes that a reply takes of which `tokens` tokens wait to be sent, each
/// with the log probabilities of as many of the most likely tokens as
/// `logprobs` says.
pub fn reply(tokens: usize, logprobs: Option<usize>) -> usize {
    tokens * (PART + logprobs.map_or(0, |top| (top + 1) * LOGPROB))
}

/// The bytes that the end of a reply with a text of `length` bytes takes.
pub fn end(length: usize) -> usize {
    LAST * length
}

/// Room for a fixed amount, which many threads take from.
pub struct Room {
    most: usize,
    used: Mutex<usize>,
    freed: Condvar,
}

impl Room {
    pub fn new(most: usize) -> Arc<Room> {
        Arc::new(Room {
            most,
            used: Mutex::new(0),
            freed: Condvar::new(),
        })
    }

    /// The bytes that it is for.
    pub fn most(&self) -> usize {
        self.most
    }

    /// Takes `n`, once that much is free. `None` if it is not after `wait`, or
    /// never can be. Without `wait` it waits as long as it takes.
    pub fn take(self: &Arc<Room>, n: usize, wait: Option<Duration>) -> Option<Held> {
        if n > self.most {
            return None;
        }
        let start = Instant::now();
        let mut used = self.used.lock().unwrap();
        while n > self.most - *used {
            used = match wait {
                None => self.freed.wait(used).unwrap(),
                Some(wait) => {
                    let left = wait.checked_sub(start.elapsed())?;
                    self.freed.wait_timeout(used, left).unwrap().0
                }
            };
        }
        *used += n;
        Some(Held {
            room: self.clone(),
            n: AtomicUsize::new(n),
        })
    }
}

/// What a request took of a [`Room`], until it is dropped.
pub struct Held {
    room: Arc<Room>,
    /// Changes only while `room.used` is locked.
    n: AtomicUsize,
}

impl Held {
    /// Holds `n` from now on. Returns false, and holds what it did, if that is
    /// more than is free now: to wait with some in hand could wait forever.
    pub fn set(&self, n: usize) -> bool {
        self.change(|_| n)
    }

    /// As [`Held::set`], with `n` more than now.
    pub fn add(&self, n: usize) -> bool {
        self.change(|held| held.saturating_add(n))
    }

    /// Gives back `n` of what it holds.
    pub fn give(&self, n: usize) {
        self.change(|held| held - n);
    }

    fn change(&self, to: impl Fn(usize) -> usize) -> bool {
        let mut used = self.room.used.lock().unwrap();
        let held = self.n.load(Ordering::Relaxed);
        let (others, n) = (*used - held, to(held));
        if n > held && n > self.room.most - others {
            return false;
        }
        *used = others + n;
        self.n.store(n, Ordering::Relaxed);
        drop(used);
        self.room.freed.notify_all();
        true
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.set(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_train::json::Json;

    #[test]
    fn a_request_waits_for_room() {
        let room = Room::new(10);
        let soon = Some(Duration::from_millis(1));
        assert!(room.take(11, None).is_none());
        let a = room.take(4, None).unwrap();
        let b = room.take(6, soon).unwrap();
        assert!(room.take(1, soon).is_none());
        // One that has some does not wait for more.
        assert!(!a.add(usize::MAX));
        assert!(!a.add(1) && a.set(3));
        assert!(room.take(1, soon).is_some());
        let waits = std::thread::spawn({
            let room = room.clone();
            move || room.take(7, None).is_some()
        });
        drop(b);
        assert!(waits.join().unwrap());
        drop(a);
        assert!(room.take(10, soon).is_some());
        assert_eq!(*room.used.lock().unwrap(), 0);
    }

    /// The values of the JSON text that takes the most memory for its length
    /// take no more than what they are counted as.
    #[test]
    fn values_take_no_more_than_counted() {
        fn bytes(v: &Json) -> usize {
            let items = |n: usize, each: usize| n.max(4).next_power_of_two() * each + 8;
            size_of::<Json>()
                + match v {
                    Json::Num(s) | Json::Str(s) => s.len().max(24) + 8,
                    Json::Arr(a) if a.is_empty() => 0,
                    Json::Arr(a) => {
                        items(a.len(), size_of::<Json>()) + a.iter().map(bytes).sum::<usize>()
                    }
                    Json::Obj(m) if m.is_empty() => 0,
                    Json::Obj(m) => {
                        let names = m.iter().map(|(k, v)| k.len().max(24) + 8 + bytes(v));
                        items(m.len(), size_of::<(String, Json)>()) + names.sum::<usize>()
                    }
                    _ => 0,
                }
        }
        for item in ["0", "[]", "{}", "[[]]", r#""""#, r#"{"a":0}"#, "null"] {
            let text = format!("[{}{item}]", format!("{item},").repeat(5000));
            let v = Json::parse(text.as_bytes()).unwrap();
            let (took, counted) = (bytes(&v), text.len() + values(text.as_bytes()));
            assert!(took <= counted, "{item}: {took} {counted}");
            let hide = |t: &str| t.replace(',', "\\u002c").replace('[', "\\u005B");
            assert_eq!(values(hide(&text).as_bytes()), values(text.as_bytes()));
        }
    }
}
