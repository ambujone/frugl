//! What `frugl serve` takes besides the model: a fixed amount, so that the
//! memory of the server is known before it starts.
//!
//! A connection waits until there is a place for it and a request until there is
//! room for its body. Until then its bytes stay with the client. A request
//! that finds no room in time, or that could never have any, is refused.

use crate::http::MAX_BODY;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The connections that are open at once. More wait to be accepted.
pub const CONNECTIONS: usize = 256;

/// The bytes that a connection takes: its stack, the headers of its request and
/// the parts of its reply.
const CONNECTION: usize = 128 << 10;

/// How many times a request is there while it is read: its body, the values in
/// it and what they become.
const TIMES: usize = 3;

/// The bytes of a JSON value besides its text. Every value but the first
/// follows one of `[`, `{`, `,` and `:`.
const VALUE: usize = 160;

/// The bytes of a text for each token of the context from which it is too long
/// without a look at its tokens.
pub const LONGEST: usize = 64;

/// The program and its libraries, and a token in the tokenizer and in what
/// keeps a reply to a schema. Measured on x86-64 Linux for tokenizers of 49,152
/// to 262,144 tokens.
const PROGRAM: usize = 24 << 20;
const TOKEN: usize = 256;

/// The bytes of a log probability as JSON, four times as the reply is put
/// together from its parts.
pub const LOGPROB: usize = 4 * 110;

/// The bytes that finding the tokens takes for each byte of a text that is one
/// word, as all of it is for Gemma's tokenizer.
const ENCODING: usize = 32;

/// The most bytes that a body has.
pub fn longest(pictures: bool) -> usize {
    if pictures { MAX_BODY } else { 10 << 20 }
}

/// The bytes that the requests that wait or run take together: at least one of
/// the longest with 19,000 values.
pub fn requests(pictures: bool) -> usize {
    body(longest(pictures)) + (3 << 20)
}

/// The bytes that the server takes besides the model and the copies of its
/// caches: the program, a tokenizer of `tokens` tokens, the connections and
/// their requests, and what `rows` replies take while they are written.
pub fn server(tokens: usize, context: usize, rows: usize, pictures: bool) -> u64 {
    let logits = (rows + 4) * tokens * size_of::<f64>();
    let guides = (rows + 1) * frugl_train::Guide::MOST;
    let text = context * LONGEST * ENCODING;
    let waiting = CONNECTIONS * CONNECTION + requests(pictures);
    (PROGRAM + tokens * TOKEN + logits + guides + text + waiting) as u64
}

/// The bytes to take for a body of `length` bytes before it is read.
pub fn body(length: usize) -> usize {
    TIMES * length
}

/// The bytes that the values in `body` take besides their text.
pub fn values(body: &[u8]) -> usize {
    let more = |b: &&u8| matches!(b, b'[' | b'{' | b',' | b':');
    VALUE * body.iter().filter(more).count()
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

    /// Takes `n`, once that much is free. `None` if it is not after `wait`, or
    /// never can be. Without `wait` it waits as long as it takes.
    pub fn take(self: &Arc<Room>, n: usize, wait: Option<Duration>) -> Option<Held> {
        if n > self.most {
            return None;
        }
        let start = Instant::now();
        let mut used = self.used.lock().unwrap();
        while *used + n > self.most {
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
            n,
        })
    }
}

/// What a thread took of a [`Room`], until it is dropped.
pub struct Held {
    room: Arc<Room>,
    n: usize,
}

impl Held {
    /// Holds `n` from now on. Returns false, and holds what it did, if that is
    /// more than is free now: to wait with some in hand could wait forever.
    pub fn set(&mut self, n: usize) -> bool {
        let mut used = self.room.used.lock().unwrap();
        let others = *used - self.n;
        if n > self.n && others + n > self.room.most {
            return false;
        }
        (*used, self.n) = (others + n, n);
        drop(used);
        self.room.freed.notify_all();
        true
    }

    /// As [`Held::set`], with `n` more than now.
    pub fn add(&mut self, n: usize) -> bool {
        self.set(self.n + n)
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
        let mut a = room.take(4, None).unwrap();
        let b = room.take(6, soon).unwrap();
        assert!(room.take(1, soon).is_none());
        // One that has some does not wait for more.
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
        }
    }
}
