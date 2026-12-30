//! Generating tokens after the tokens a model has read, with a KV cache
//! that the caller keeps between replies.

use crate::chat::End;
use crate::sample::{check_numbers, pick, pick_at};
use crate::shelf::{self, Link, Shelf};
use crate::{Device, Feed, Guide, Kv, Logits, Placed, Rng};
use std::time::SystemTime;

/// How to draw the tokens of a reply. A token is drawn from those that
/// pass `top_k`, then `top_p`, then `min_p`, with the probabilities of the
/// softmax of the logits over `temperature`.
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct Draw {
    /// Divides the logits before the softmax. 0 takes the most likely
    /// token every time.
    pub temperature: f64,
    /// Draws only from the `top_k` most likely tokens. 0 draws from every
    /// token.
    pub top_k: usize,
    /// Draws only from the most likely tokens whose probabilities add up
    /// to at least `top_p`. 1 draws from every token.
    pub top_p: f64,
    /// Draws only from the tokens at least `min_p` times as likely as the
    /// most likely one. 0 draws from every token.
    pub min_p: f64,
    /// The most tokens in a reply.
    pub max: usize,
    /// Gives the caller the logits of each token with it. Every token then
    /// waits for the host, which a GPU does not need otherwise.
    pub logits: bool,
}

impl Draw {
    /// Draws at `temperature` from every token, at most `max` of them.
    pub fn new(temperature: f64, max: usize) -> Draw {
        Draw {
            temperature,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            max,
            logits: false,
        }
    }

    pub fn check(&self) -> Result<(), String> {
        if !(self.temperature >= 0.0 && self.temperature.is_finite()) {
            return Err(format!("bad temperature {}", self.temperature));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(format!(
                "bad top_p {}, it must be above 0 and at most 1",
                self.top_p
            ));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(format!("bad min_p {}, it must be from 0 to 1", self.min_p));
        }
        Ok(())
    }

    /// Draws a token from `logits` with `rng`. Each token drawn at a
    /// temperature above 0 takes one value of `rng`.
    pub fn pick(&self, logits: &[f64], rng: &mut Rng) -> usize {
        if self.temperature == 0.0 {
            return pick(logits, 0.0, rng);
        }
        self.pick_at(logits, rng.uniform())
    }

    /// Draws a token from `logits` at a temperature above 0 with `u` from
    /// `[0, 1)`. From every token it is the first at which the running sum
    /// of the probabilities passes `u`. Otherwise it is the first such
    /// token in the order of the probabilities among those that pass the
    /// filters, the most likely first.
    pub(crate) fn pick_at(&self, logits: &[f64], u: f64) -> usize {
        if self.top_k == 0 && self.top_p >= 1.0 && self.min_p == 0.0 {
            return pick_at(logits, self.temperature, u);
        }
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // The most likely token has 1.
        let p: Vec<f64> = (logits.iter())
            .map(|&l| ((l - max) / self.temperature).exp())
            .collect();
        let by_p = |a: &usize, b: &usize| p[*b].total_cmp(&p[*a]).then(a.cmp(b));
        // Only the tokens that min_p keeps can pass, which saves sorting
        // the others.
        let mut order: Vec<usize> = (0..p.len()).filter(|&i| p[i] >= self.min_p).collect();
        if self.top_k > 0 && self.top_k < order.len() {
            order.select_nth_unstable_by(self.top_k - 1, by_p);
            order.truncate(self.top_k);
        }
        // No logit is a finite number.
        if order.is_empty() {
            return 0;
        }
        order.sort_unstable_by(by_p);
        let total: f64 = order.iter().map(|&i| p[i]).sum();
        let (mut kept, mut sum) = (0, 0.0);
        for &i in &order {
            sum += p[i];
            kept += 1;
            if sum >= self.top_p * total {
                break;
            }
        }
        let mut u = u * sum;
        for &i in &order[..kept] {
            if u < p[i] {
                return i;
            }
            u -= p[i];
        }
        order[kept - 1]
    }
}

/// How [`Context::generate`] read the tokens that the model had not read,
/// after those the KV cache held.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Read {
    /// One at a time: this many.
    Steps(usize),
    /// In the chunks of a prefill: this many. A model without a KV cache
    /// holds none, so it reads every token.
    Prefill(usize),
}

/// The tokens of a conversation with a model that keeps a KV cache: those
/// the model has read or written, of which the cache holds a prefix, and
/// those appended after them. The cache can go back to a shorter prefix,
/// so a conversation that changes only at its end is read only from
/// there.
#[derive(Clone, Debug)]
pub struct Context {
    tokens: Vec<u32>,
    /// The pictures among the tokens, in order.
    pictures: Vec<Placed>,
    /// How many of `tokens` the model's cache holds.
    fed: usize,
    /// The tokens the model sees, its `T`.
    t: usize,
    /// The tokens a call of the model's prefill reads, its `W`.
    chunk: usize,
    /// The tokens a call of the model's short prefill reads, if it has
    /// one.
    short: Option<usize>,
    /// The [`prefill`] of the device that the model runs on.
    prefill: usize,
    /// The tokens a reply draws from.
    classes: usize,
    /// Whether the model is [`Kv::recurrent`], so that its cache cannot go
    /// back to a shorter prefix, except to one of `saves`.
    recurrent: bool,
    /// Whether [`Kv::window`] holds of the model, so that its cache can go
    /// back only a few tokens, or to one of `saves`.
    window: bool,
    /// The most tokens that the model has read since its cache was empty or
    /// last put back.
    top: usize,
    /// The prefixes whose state a model whose cache cannot go back to all of
    /// them has a copy of, by their slot and length, the one used last at the
    /// end. All are prefixes of `tokens` that the cache holds.
    saves: Vec<(usize, usize)>,
    /// The slots of the states at the end of the last prompt and before its
    /// `header`. Those of one prompt are kept, so that a long row of short
    /// turns leaves the others.
    ended: Vec<usize>,
    /// The slot of the state to put back before the next token is read.
    back: Option<usize>,
    /// Where the tokens last changed, if the model has to read tokens
    /// before that again.
    split: Option<usize>,
    /// Where the next prompt is expected to leave this one.
    leave: Option<usize>,
    /// Where the header of the reply starts, which the same prompt with one
    /// more message does not have.
    header: Option<usize>,
    /// What replies keep to.
    guide: Option<Guide>,
    /// The tokens of the last prompt of [`Context::turn`] that the next
    /// prompt of the conversation holds too.
    asked: usize,
    /// The bytes that the copies of `parked` may take.
    room: usize,
    /// The conversations whose cache has a copy, the one used last at the
    /// end.
    parked: Vec<Parked>,
    /// The slot of the copy that this conversation came from, which holds
    /// what it was, and how many of the first positions the cache still
    /// holds with the bits of that copy.
    base: Option<(usize, usize)>,
    /// The chats on the disk (see [`Context::keep_on`]).
    shelf: Option<Shelf>,
    /// The file there that holds the start of this conversation.
    link: Option<Link>,
}

/// A copy of the cache of a conversation, which [`Context::turn`] made.
#[derive(Clone, Debug)]
struct Parked {
    /// The slot of the model that holds the copy.
    slot: usize,
    /// The tokens whose positions it holds.
    tokens: Vec<u32>,
    /// The [`Context`]'s `top` when it was made.
    top: usize,
    bytes: usize,
    /// The [`Context`]'s `asked` of its conversation.
    asked: usize,
    /// The [`Context`]'s `saves` of its conversation.
    saves: Vec<(usize, usize)>,
    /// The [`Context`]'s `link` of its conversation.
    link: Option<Link>,
    /// When it was made.
    used: SystemTime,
}

impl Parked {
    /// How many of the first `n` tokens a recurrent model can go on after:
    /// those before a state that was saved.
    fn saved(&self, n: usize) -> Option<(usize, usize)> {
        let before = self.saves.iter().filter(|s| s.1 <= n);
        before.copied().max_by_key(|s| s.1)
    }
}

/// The most states of a recurrent model that a [`Context`] keeps copies
/// of. Those of Qwen3.5-0.8B take about 10 MB each.
const SAVES: usize = 5;

/// The most states that a [`Context`] keeps copies of, for a model that is
/// `recurrent` or has windows. Those of windows are larger: one is for the
/// start that prompts share and one for where the next prompt leaves this one.
pub(crate) const fn most_saves(recurrent: bool) -> usize {
    if recurrent { SAVES } else { 2 }
}

/// The fewest tokens that a copy of the state of a recurrent model has to
/// save the next prompt from reading again.
const WORTH: usize = 64;

impl Context {
    /// An empty context for a model on `device` that sees `t` tokens,
    /// reads `chunk` of them at once in a prefill and draws from its first
    /// `classes` tokens.
    pub fn new(t: usize, chunk: usize, classes: usize, device: Device) -> Context {
        Context {
            tokens: Vec::new(),
            pictures: Vec::new(),
            fed: 0,
            t,
            chunk: chunk.clamp(1, t.max(1)),
            short: None,
            prefill: prefill(device),
            classes,
            recurrent: false,
            window: false,
            top: 0,
            saves: Vec::new(),
            ended: Vec::new(),
            back: None,
            split: None,
            leave: None,
            header: None,
            guide: None,
            asked: 0,
            room: 0,
            parked: Vec::new(),
            base: None,
            shelf: None,
            link: None,
        }
    }

    /// The context of a server whose clients take turns: copies of the
    /// caches of their conversations may take `bytes` (see
    /// [`Context::turn`]).
    pub fn with_room(mut self, bytes: usize) -> Context {
        self.room = bytes;
        self
    }

    /// Keeps the chats of a server on `shelf`, to go on with them after a
    /// restart: [`Context::turn`] takes the longest start of a prompt from
    /// there if neither the cache nor a copy of it holds as much, and
    /// [`Context::keep`] puts the chat there.
    pub fn keep_on(&mut self, shelf: Shelf) {
        self.shelf = Some(shelf);
    }

    /// Writes what the disk does not hold yet of the conversation in the cache,
    /// and then of those that have a copy, until `busy` says that a request
    /// waits.
    pub fn keep(&mut self, logits: &mut Logits, busy: &mut dyn FnMut() -> bool) {
        let Some(shelf) = &mut self.shelf else {
            return;
        };
        // Before the state to go back to is put back the cache holds another.
        if self.back.is_none()
            && self.pictures.is_empty()
            && let Some(held) = logits.held()
        {
            let saves = self.saves.iter();
            let chat = shelf::Chat {
                tokens: self.tokens[..self.fed].to_vec(),
                top: self.top.max(self.fed),
                asked: self.asked,
                saves: saves
                    .map(|s| (s.0, s.1, self.ended.contains(&s.0)))
                    .collect(),
            };
            shelf.put(&chat, held, &mut self.link, None, busy);
        }
        // A request that comes right after a reply pushes its conversation out
        // before it is written. The copy that the one in the cache came from
        // holds an earlier state of it.
        for p in self.parked.iter_mut().rev() {
            if busy() {
                return;
            }
            if self.base.is_none_or(|b| b.0 != p.slot)
                && shelf.lacks(&p.tokens, p.link.as_ref())
                && let Some(held) = logits.copy(p.slot)
            {
                let chat = shelf::Chat {
                    tokens: p.tokens.clone(),
                    top: p.top,
                    asked: p.asked,
                    saves: p.saves.iter().map(|s| (s.0, s.1, false)).collect(),
                };
                let used = Some(p.used);
                shelf.put(&chat, held, &mut p.link, used, busy);
            }
        }
    }

    /// Makes the conversation that of the file `id`, as it was when it was
    /// written, to go on with `prompt`. What was in the cache is gone.
    fn take(&mut self, logits: &mut Logits, id: u64, prompt: &[u32]) {
        self.forget();
        self.tokens.clear();
        self.pictures.clear();
        let used = self.saved_slots();
        let free = (0..).filter(|k| !used.contains(k));
        let (Some(shelf), Some(held)) = (&mut self.shelf, logits.held()) else {
            return;
        };
        let Some((chat, link)) = shelf.take(id, prompt, held, free) else {
            return;
        };
        self.fed = chat.tokens.len();
        (self.tokens, self.top, self.asked) = (chat.tokens, chat.top, chat.asked);
        self.saves = chat.saves.iter().map(|s| (s.0, s.1)).collect();
        let ended = chat.saves.iter().filter(|s| s.2);
        self.ended = ended.map(|s| s.0).collect();
        self.link = Some(link);
        logits.keep_saves(&self.saved_slots());
    }

    /// Keeps the next replies to `guide`, and gives back what kept the ones
    /// before.
    pub fn keep_to(&mut self, guide: Option<Guide>) -> Option<Guide> {
        std::mem::replace(&mut self.guide, guide)
    }

    /// The context of a [`Kv::recurrent`] model: one whose tokens change
    /// before the end of what the cache holds is read from the last saved
    /// state before the change, or from the start. The state at the change
    /// is then saved, since prompts that share a long start, such as the
    /// same instructions, often come one after another.
    pub fn recurrent(mut self) -> Context {
        self.recurrent = true;
        self
    }

    /// Says that the prompt after this one is likely to change at `n`, such as
    /// where a chat template writes a reply in another way once it is not the
    /// last. A [`Context::recurrent`] model or one with a [`Context::window`]
    /// then saves the state there as it reads the prompt, and does not have to
    /// read all of it again to do so.
    pub fn leave_at(&mut self, n: usize) {
        self.leave = (self.recurrent || self.window).then_some(n);
    }

    /// Says that the header of the reply starts at `n`. A [`Kv::recurrent`]
    /// model then saves the state there, so that a prompt that is asked again,
    /// or goes on after a reply that was stopped, is not read again.
    pub fn reply_at(&mut self, n: usize) {
        self.header = Some(n);
    }

    /// The context of a model of which [`Kv::window`] holds: tokens that
    /// change too long before the last one read are read as
    /// those of [`Context::recurrent`] are, with at most two saved states,
    /// each of which takes as much memory as the windows do.
    pub fn window(mut self) -> Context {
        self.window = true;
        self
    }

    /// The context of a model that also has a prefill of `short` tokens
    /// (see [`Kv::reads`]) on `device`.
    ///
    /// On a CPU a chunk of 64 takes as long as more than 21 steps, so fewer
    /// tokens are read sooner one at a time. The CPU of a Mac was not
    /// measured and keeps the value of [`prefill`].
    pub fn with_short(mut self, short: usize, device: Device) -> Context {
        self.short = Some(short);
        if device == Device::Cpu && !cfg!(target_os = "macos") {
            self.prefill = 3;
        }
        self
    }

    /// Whether [`Kv::window`] holds of the model.
    pub fn has_window(&self) -> bool {
        self.window
    }

    /// The tokens the model sees, its `T`.
    pub fn size(&self) -> usize {
        self.t
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The tokens a reply draws from.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// How many of the tokens the model's cache holds.
    pub fn cached(&self) -> usize {
        self.fed
    }

    pub fn append(&mut self, tokens: &[u32]) {
        self.append_with(tokens, Vec::new());
    }

    /// As [`Context::append`] for tokens with `pictures`, whose places count
    /// from the first of `tokens`.
    pub fn append_with(&mut self, tokens: &[u32], pictures: Vec<Placed>) {
        let before = self.tokens.len();
        self.pictures.extend(pictures.into_iter().map(|x| Placed {
            start: before + x.start,
            ..x
        }));
        self.tokens.extend_from_slice(tokens);
    }

    /// Keeps the first `n` tokens and the pictures that end among them. The
    /// cache keeps what it holds of them. If it cannot go back to them, it
    /// keeps the longest prefix with a saved state.
    pub fn truncate(&mut self, n: usize) {
        (self.leave, self.header) = (None, None);
        self.tokens.truncate(n);
        self.pictures.retain(|x| x.end() <= n);
        self.top = self.top();
        let near = self.goes_back(n);
        self.saves.retain(|s| s.1 <= n);
        if near {
            self.fed = self.fed.min(n);
            self.split = self.split.filter(|&at| at <= n);
        } else {
            let longest = (0..self.saves.len()).max_by_key(|&i| self.saves[i].1);
            let used = longest.map(|i| self.saves.remove(i));
            self.saves.extend(used);
            self.back = used.map(|s| s.0);
            self.fed = used.map_or(0, |s| s.1);
            self.top = self.fed;
            self.split = Some(n);
        }
        if self.fed == 0 {
            // The model starts again at the first token.
            self.top = 0;
        }
        self.base = self.base.map(|(slot, held)| (slot, held.min(self.fed)));
        self.link_holds(self.fed);
    }

    /// Says that only the first `n` positions of the cache have the bits of the
    /// file.
    fn link_holds(&mut self, n: usize) {
        if let Some(link) = &mut self.link {
            link.n = link.n.min(n);
        }
    }

    /// The most tokens that the model has read since its cache was empty or
    /// last put back.
    pub fn top(&self) -> usize {
        self.top.max(self.fed)
    }

    /// Whether the cache can go back to its first `n` tokens as it is.
    pub fn goes_back(&self, n: usize) -> bool {
        n >= self.fed || !self.recurrent && (!self.window || Kv::goes_back(self.top(), n))
    }

    /// Forgets what the cache holds, as after a step that failed.
    fn forget(&mut self) {
        self.fed = 0;
        self.base = None;
        self.link = None;
        self.top = 0;
        self.saves.clear();
        self.back = None;
        self.ended.clear();
        self.split = None;
    }

    pub fn reset(&mut self) {
        self.truncate(0);
    }

    /// Makes `prompt` the tokens, keeping the longest prefix that the
    /// cache holds and that leaves at least one token of `prompt` to read,
    /// whose logits give the first token of a reply. Returns the number
    /// of tokens that the cache holds.
    pub fn reuse(&mut self, prompt: &[u32]) -> usize {
        self.reuse_with(prompt, Vec::new())
    }

    /// As [`Context::reuse`] for a prompt with `pictures`, in order. Where
    /// the prompt has another picture than the cache the kept prefix ends.
    pub fn reuse_with(&mut self, prompt: &[u32], pictures: Vec<Placed>) -> usize {
        let shared = (self.tokens[..self.fed].iter().zip(prompt))
            .take_while(|(a, b)| a == b)
            .count();
        let differ = (0..self.pictures.len().max(pictures.len()))
            .map(|i| [self.pictures.get(i), pictures.get(i)])
            .find(|[a, b]| a != b);
        let same = (differ.into_iter().flatten().flatten())
            .map(|x| x.start)
            .min();
        let kept = shared
            .min(same.unwrap_or(shared))
            .min(prompt.len().saturating_sub(1));
        self.truncate(kept);
        self.append(&prompt[kept..]);
        self.pictures = pictures;
        self.fed
    }

    /// As [`Context::reuse_with`] for the model `logits`, when several
    /// conversations take turns. The next prompt of a conversation leaves
    /// out the last `block` tokens of this one, such as the empty think
    /// block that Qwen3's template writes only before a new reply. A prompt
    /// belongs to another conversation if it differs from the last prompt
    /// before those and that drops at least [`WORTH`] tokens of the cache.
    /// One that differs only after that holds the last reply in other
    /// tokens. The cache of the conversation that is pushed out is then
    /// copied, as far as [`Context::with_room`] has room: the copies used
    /// longest ago go first, but not the one that `prompt` goes on with. A
    /// prompt that goes on with a conversation that has a copy gets its
    /// cache back, so only its new tokens are read. The cache then holds
    /// the bytes that it held when that conversation ran last, so its
    /// replies are those of a model that it has for itself. A conversation
    /// without a copy is read again, as by [`Context::reuse_with`]: that of
    /// a model that cannot copy its cache, one with
    /// pictures, one whose copy had no room and one that the next prompt
    /// took fewer tokens from than [`WORTH`].
    pub fn turn(
        &mut self,
        logits: &mut Logits,
        prompt: &[u32],
        block: usize,
        pictures: Vec<Placed>,
    ) -> Result<usize, String> {
        let mut leaves = 0;
        if (self.room > 0 || self.shelf.is_some()) && logits.parks(1, 1) > 0 {
            self.put_back(logits)?;
            let shared = |held: &[u32]| held.iter().zip(prompt).take_while(|(a, b)| a == b).count();
            let here = shared(&self.tokens[..self.fed]);
            // What is left of it if the cache cannot go back that far.
            let saved = self.saves.iter().map(|s| s.1).filter(|&n| n <= here);
            let left = match self.goes_back(here) {
                true => here,
                false => saved.max().unwrap_or(0),
            };
            let (window, recurrent) = (self.window, self.recurrent);
            // What the conversation in the cache was is not worth more than
            // what it is.
            let back = (self.parked.iter())
                .filter(|p| pictures.is_empty() && self.base.is_none_or(|b| b.0 != p.slot))
                .map(|p| match (shared(&p.tokens), recurrent) {
                    // A token of the prompt has to be left to read.
                    (n, true) => (
                        p.saved(n.min(prompt.len().saturating_sub(1)))
                            .map_or(0, |s| s.1),
                        p,
                    ),
                    (n, false) => (n, p),
                })
                .map(|(n, p)| (n, p.slot, p.top))
                .filter(|&(n, _, top)| recurrent || !window || Kv::goes_back(top, n))
                .max_by_key(|&(n, ..)| n)
                .filter(|&(n, ..)| n > left);
            let most = back.map_or(left, |b| b.0);
            let file = (self.shelf.as_ref().filter(|_| pictures.is_empty()))
                .and_then(|s| s.find(prompt, recurrent, window))
                .filter(|&(_, n)| n >= most + WORTH);
            let back = back.filter(|_| file.is_none());
            // A prompt that no state helps leaves a chat on the disk where it
            // would leave one in the cache.
            if (recurrent || window) && file.is_none() && pictures.is_empty() {
                leaves = self.shelf.as_ref().map_or(0, |s| s.shared(prompt));
            }
            if here < self.asked && self.fed - here >= WORTH {
                // The next prompt of that conversation leaves out what
                // follows `at`. If the windows cannot go back there, the copy
                // is of the last state that was saved before it.
                let at = self.asked;
                let saved = self.saves.iter().any(|s| s.1 <= at);
                if window && !recurrent && block > 0 && saved && !self.goes_back(at) {
                    self.truncate(at);
                    self.put_back(logits)?;
                }
                self.park(logits, back.map(|b| b.1))?;
            }
            if let Some((id, _)) = file {
                self.take(logits, id, prompt);
            }
            if let Some((n, slot, top)) = back {
                self.forget();
                logits.fetch(slot, n)?;
                let at = self.parked.iter().position(|p| p.slot == slot);
                let from = self.parked.remove(at.expect("park keeps it"));
                self.tokens = from.tokens[..n].to_vec();
                self.pictures.clear();
                self.fed = n;
                self.top = top;
                if recurrent {
                    let (state, _) = from.saved(n).expect("it goes on after a saved state");
                    self.top = n;
                    self.saves = from.saves.iter().copied().filter(|s| s.1 <= n).collect();
                    self.back = Some(state);
                }
                self.base = Some((slot, n));
                self.link = from.link.clone();
                self.link_holds(n);
                self.parked.push(from);
            }
            // A prompt that leaves the copy before its last reply starts
            // another conversation, which gets a copy of its own.
            let here = back.map_or(here, |b| b.0);
            let same = |slot| (self.parked.iter()).any(|p| p.slot == slot && here >= p.asked);
            self.base = self.base.filter(|b| same(b.0));
        }
        self.asked = prompt.len().saturating_sub(block);
        let held = self.reuse_with(prompt, pictures);
        if leaves > held {
            self.split = self.split.max(Some(leaves));
        }
        if self.window && block > 0 {
            self.leave_at(self.asked);
        }
        Ok(held)
    }

    /// Copies the cache of the conversation, unless it has pictures. If the
    /// conversation came from a copy, that copy gets the positions that
    /// changed. The copies used longest ago are freed first to make room, but
    /// never the one in the slot `next`. A copy that the room cannot hold with
    /// that one is not made.
    fn park(&mut self, logits: &mut Logits, next: Option<usize>) -> Result<(), String> {
        let tokens = self.tokens[..self.fed].to_vec();
        let base = self.base.take();
        let top = self.top();
        let bytes = logits.parks(tokens.len(), top);
        let held = |parked: &[Parked]| -> usize { parked.iter().map(|p| p.bytes).sum() };
        let stays = self.parked.iter().find(|p| Some(p.slot) == next);
        let stays = stays.map_or(0, |p| p.bytes);
        if !self.pictures.is_empty() || stays + bytes > self.room {
            return Ok(());
        }
        let (slot, from) = base.unwrap_or_else(|| {
            let free = |k: &usize| self.parked.iter().all(|p| p.slot != *k);
            ((0..).find(free).expect("some slot is free"), 0)
        });
        self.parked.retain(|p| p.slot != slot);
        // A copy of an earlier state of this conversation is of no use, and
        // neither is the one used longest ago if the room is full.
        while let Some(i) = (self.parked.iter())
            .position(|p| Some(p.slot) != next && tokens.starts_with(&p.tokens))
            .or_else(|| {
                let full = held(&self.parked) + bytes > self.room;
                let goes = |p: &Parked| full && Some(p.slot) != next;
                self.parked.iter().position(goes)
            })
        {
            logits.free(self.parked.remove(i).slot);
        }
        // The conversation may go on after its last reply.
        if self.recurrent && self.saves.iter().all(|s| s.1 != self.fed) {
            self.save(logits)?;
        }
        logits.keep_saves(&self.saved_slots());
        if let Err(e) = logits.park(slot, from, tokens.len(), top) {
            logits.free(slot);
            return Err(e);
        }
        self.parked.push(Parked {
            slot,
            tokens,
            top,
            bytes,
            asked: self.asked,
            // Windows are copied with the rest of the cache.
            saves: match self.recurrent {
                true => self.saves.clone(),
                false => Vec::new(),
            },
            link: self.link.clone(),
            used: SystemTime::now(),
        });
        Ok(())
    }

    /// Makes `tokens` those that the cache holds, for a caller that wrote
    /// the cache itself, from one that had read `top` tokens. Not for a
    /// [`Kv::recurrent`] model.
    pub fn holds(&mut self, tokens: &[u32], top: usize) {
        self.forget();
        self.pictures.clear();
        self.tokens = tokens.to_vec();
        self.fed = tokens.len();
        self.top = top;
    }

    /// Puts back the state that [`Context::truncate`] went back to.
    fn put_back(&mut self, logits: &mut Logits) -> Result<(), String> {
        match self.back.take() {
            Some(slot) => logits.restore(slot).inspect_err(|_| self.forget()),
            None => Ok(()),
        }
    }

    /// Reads the tokens that the cache does not hold, as [`Context::read`]
    /// does, after the state to go back to is put back. Where the tokens last
    /// changed, and where the next prompt is expected to leave this one, it
    /// saves the state. Also returns whether every token was fed alone.
    fn read_all(&mut self, logits: &mut Logits, cache: bool) -> Result<(Vec<f64>, bool), String> {
        let new = self.tokens.len() - self.fed;
        let fed = self.fed;
        self.put_back(logits)?;
        // Whether every token was fed alone.
        let mut steps = true;
        if let Some(at) = self.split.take().filter(|_| cache) {
            // One more call of the prefill has to be worth it.
            if at < self.tokens.len() && at >= self.fed + WORTH.max(new / 4) {
                steps &= self.read(logits, cache, at)?.1;
                self.save(logits)?;
            }
        }
        if self.recurrent && cache {
            let header = self.header.take();
            let old =
                |ended: &[usize], s: &(usize, usize)| ended.contains(&s.0) && Some(s.1) != header;
            self.saves.retain(|s| !old(&self.ended, s));
            self.ended.retain(|e| self.saves.iter().any(|s| s.0 == *e));
            if let Some(at) = header
                && at > self.fed
                && at < self.tokens.len()
            {
                steps &= self.read(logits, cache, at)?.1;
                self.save_end(logits)?;
            }
        }
        if let Some(at) = self.leave.take().filter(|_| cache)
            && at < self.tokens.len()
        {
            // A window that has read past `at` no longer holds what comes
            // before it. Short turns add up until a save is worth it. A
            // recurrent model saves them until the next prompt.
            let last = self.saves.iter().map(|s| s.1).max();
            let worth = match self.recurrent {
                true => at > self.fed,
                false => at >= self.top() && last.is_none_or(|n| at >= n + WORTH),
            };
            if worth {
                if at > self.fed {
                    steps &= self.read(logits, cache, at)?.1;
                }
                match self.recurrent && at < fed + WORTH {
                    true => self.save_end(logits)?,
                    false => self.save(logits)?,
                }
            }
        }
        let (row, last) = self.read(logits, cache, self.tokens.len())?;
        // The next prompt may have the reply in other words, as when a client
        // trims it, and then goes on from here.
        if self.recurrent && cache && self.saves.iter().all(|s| s.1 != self.fed) {
            self.save_end(logits)?;
        }
        Ok((row, steps && last))
    }

    /// Reads the tokens that the cache does not hold with `logits`, which
    /// keeps a KV cache, as [`Context::generate`] reads them before a
    /// reply. Returns the logits after them and how it read them. There
    /// has to be such a token.
    pub fn read_new(&mut self, logits: &mut Logits) -> Result<(Vec<f64>, Read), String> {
        let new = self.tokens.len() - self.fed;
        match self.read_all(logits, true) {
            Ok((row, true)) => Ok((row, Read::Steps(new))),
            Ok((row, false)) => Ok((row, Read::Prefill(new))),
            Err(e) => {
                // A step that failed may have changed the cache.
                self.forget();
                Err(e)
            }
        }
    }

    /// Generates a reply after the tokens with `logits`, which keeps a KV
    /// cache if `cache` is set, drawing with `draw` and `rng`. The reply
    /// ends at a token of `stops`, which it leaves out, at `draw.max`
    /// tokens, when the tokens fill the context or when `on_token`, which
    /// gets each token as it is drawn, returns false. With `draw.logits`
    /// it also gets the logits that the token was drawn from, one for each
    /// token a reply draws from. The tokens of the reply follow the earlier
    /// tokens in [`Context::tokens`].
    pub fn generate(
        &mut self,
        logits: &mut Logits,
        cache: bool,
        draw: &Draw,
        stops: &[u32],
        rng: &mut Rng,
        on_token: &mut dyn FnMut(u32, Option<&[f64]>) -> bool,
    ) -> Result<(End, Read), String> {
        draw.check()?;
        if self.tokens.len() >= self.t {
            return Err(format!(
                "the conversation takes {} tokens, and the model reads at most {}",
                self.tokens.len(),
                self.t - 1
            ));
        }
        if self.fed == self.tokens.len() {
            return Err("internal error: no token to read before a reply".into());
        }
        let mut guide = self.guide.take();
        let reply = self.reply(logits, cache, draw, stops, rng, on_token, guide.as_mut());
        self.guide = guide;
        if reply.is_err() {
            // A step that failed may have changed the cache. The next turn
            // reads all again, as it does for one conversation alone.
            if let Some((slot, _)) = self.base {
                logits.free(slot);
                self.parked.retain(|p| p.slot != slot);
            }
            self.forget();
            logits.keep_saves(&self.saved_slots());
        }
        reply
    }

    /// Reads the tokens before position `n` that the cache does not hold.
    /// Returns the logits after them and whether each was fed alone.
    fn read(
        &mut self,
        logits: &mut Logits,
        cache: bool,
        n: usize,
    ) -> Result<(Vec<f64>, bool), String> {
        // A call of a prefill that reads `w` tokens costs about as much as
        // feeding `w / prefill` tokens one at a time.
        let calls = Kv::reads(
            self.chunk,
            self.short,
            self.recurrent.then_some(self.t),
            self.fed,
            n,
        );
        let read: usize = calls.iter().map(|c| c.0).sum();
        let steps = cache && (n - self.fed) * self.prefill <= read;
        // A prefill may write positions that the cache holds again, with
        // other bits.
        if let (Some((_, held)), false, Some(first)) = (&mut self.base, steps, calls.first()) {
            *held = first.1.min(*held);
        }
        if let (false, Some(first)) = (steps, calls.first()) {
            self.link_holds(first.1);
        }
        let mut row = Vec::new();
        if steps {
            while self.fed < n {
                row = logits.logits(Feed::Next(self.tokens[self.fed], self.fed))?;
                self.fed += 1;
            }
        } else {
            let from = if cache { self.fed } else { 0 };
            row = logits.logits(Feed::Window(&self.tokens[..n], from))?;
            self.fed = n;
        }
        Ok((row, steps))
    }

    /// Saves the state as [`Context::save`] does, until the next prompt.
    fn save_end(&mut self, logits: &mut Logits) -> Result<(), String> {
        self.save(logits)?;
        let last = self.saves.last().filter(|s| s.1 == self.fed);
        self.ended.extend(last.map(|s| s.0));
        Ok(())
    }

    /// Saves the state after the tokens that the cache holds, in a free
    /// slot or in that of the save not used for the longest time.
    fn save(&mut self, logits: &mut Logits) -> Result<(), String> {
        let most = most_saves(self.recurrent);
        if self.saves.len() == most {
            self.saves.remove(0);
        }
        let mut used = self.saved_slots();
        let slot = (0..)
            .find(|k| !used.contains(k))
            .expect("some slot is free");
        self.ended.retain(|&ended| ended != slot);
        used.push(slot);
        logits.keep_saves(&used);
        if let Some(link) = &mut self.link {
            link.saved(self.fed);
        }
        if logits.save(slot)? {
            self.saves.push((slot, self.fed));
        }
        Ok(())
    }

    /// The slots of the states that this conversation and the copies of the
    /// others go back to.
    fn saved_slots(&self) -> Vec<usize> {
        let parked = self.parked.iter().flat_map(|p| &p.saves);
        parked.chain(&self.saves).map(|s| s.0).collect()
    }

    /// Reads the new tokens and draws a reply, as [`Context::generate`]
    /// says.
    #[allow(clippy::too_many_arguments)]
    fn reply(
        &mut self,
        logits: &mut Logits,
        cache: bool,
        draw: &Draw,
        stops: &[u32],
        rng: &mut Rng,
        on_token: &mut dyn FnMut(u32, Option<&[f64]>) -> bool,
        mut guide: Option<&mut Guide>,
    ) -> Result<(End, Read), String> {
        logits.show(&self.pictures)?;
        let new = self.tokens.len() - self.fed;
        let (mut row, steps) = self.read_all(logits, cache)?;
        let read = match (steps, cache) {
            (true, _) => Read::Steps(new),
            (false, true) => Read::Prefill(new),
            (false, false) => Read::Prefill(self.tokens.len()),
        };
        let mut end = End::Length;
        let start = self.tokens.len();
        while self.tokens.len() - start < draw.max {
            // The tokens that still fit.
            let left = start.saturating_add(draw.max).min(self.t) - self.tokens.len();
            let drawn = &row[..self.classes.min(row.len())];
            check_numbers(drawn)?;
            let next = match &mut guide {
                Some(g) => draw.pick(&g.keep(drawn, stops, left)?, rng),
                None => draw.pick(drawn, rng),
            } as u32;
            if stops.contains(&next) {
                end = End::Stop;
                break;
            }
            self.tokens.push(next);
            let more = guide.as_mut().is_none_or(|g| g.push(next));
            if !on_token(next, draw.logits.then_some(drawn)) || !more {
                end = End::Stop;
                break;
            }
            if self.tokens.len() == self.t {
                end = End::Context;
                break;
            }
            // The next reply reads the last token, if it needs it.
            if left == 1 {
                break;
            }
            let free = (guide.as_mut()).map_or(left - 1, |g| g.free(left - 1));
            if cache && !draw.logits && free > 0 {
                // The rest of the reply, or its text until a guide has a
                // say, each token fed alone. The token that ends it is not
                // fed, like the last one of a reply that takes all its
                // tokens.
                let (tokens, fed) = (&mut self.tokens, &mut self.fed);
                let pos = tokens.len() - 1;
                logits.steps(next, pos, self.classes, draw, rng, free, &mut |k| {
                    *fed = tokens.len();
                    if stops.contains(&k) {
                        end = End::Stop;
                        return false;
                    }
                    tokens.push(k);
                    let at = guide.as_ref().map(|g| g.at());
                    let more = guide.as_mut().is_none_or(|g| g.push(k));
                    if !on_token(k, None) || !more {
                        end = End::Stop;
                        return false;
                    }
                    at == guide.as_ref().map(|g| g.at())
                })?;
                if end == End::Stop {
                    break;
                }
                if self.tokens.len() == self.t {
                    end = End::Context;
                    break;
                }
                if self.tokens.len() - start == draw.max {
                    break;
                }
            }
            let last = self.tokens.len() - 1;
            row = match cache {
                true => logits.logits(Feed::Next(self.tokens[last], last))?,
                false => logits.logits(Feed::Window(&self.tokens, 0))?,
            };
            self.fed = self.tokens.len();
        }
        Ok((end, read))
    }
}

/// How many times faster than one token at a time a model with a KV
/// cache on `device` reads a prompt in its prefill.
///
/// Measured in q4 at a context of 4096, a chunk of 64 took as long as about
/// 11 steps with Qwen3-0.6B on a Tesla T4, 9 with Qwen3-8B on an L4 and 9
/// with SmolLM2-135M on the Metal GPU of an M4, where a chunk of 256 took
/// as long as 25 to 40. With 8, chunks of 64 are used from 9 new tokens on.
fn prefill(device: Device) -> usize {
    match device {
        Device::Metal | Device::Vulkan | Device::Cuda | Device::CudaEmulated => 8,
        Device::Cpu => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Picture;
    use std::sync::Arc;

    /// A model whose next token is always the one after the token it was
    /// fed, and which records the positions it reads.
    fn counting(read: &mut Vec<(u32, usize)>) -> impl FnMut(Feed) -> Result<Vec<f64>, String> {
        move |f: Feed| {
            let last = match f {
                Feed::Next(k, pos) => {
                    read.push((k, pos));
                    k
                }
                Feed::Window(w, from) => {
                    read.extend(w.iter().enumerate().skip(from).map(|(p, &k)| (k, p)));
                    *w.last().unwrap()
                }
            };
            let mut row = vec![0.0; 100];
            row[(last as usize + 1) % 100] = 1.0;
            Ok(row)
        }
    }

    fn greedy(max: usize) -> Draw {
        Draw::new(0.0, max)
    }

    /// A prompt that extends the conversation is read only from where the
    /// conversation the cache holds ends, and a prompt that changes it
    /// is read from where the two differ.
    #[test]
    fn a_prompt_is_read_after_the_prefix_the_cache_holds() {
        let mut read = Vec::new();
        let mut ctx = Context::new(64, 64, 100, Device::Cpu);
        let mut rng = Rng(0);
        let mut run = |ctx: &mut Context, prompt: &[u32], read: &mut Vec<(u32, usize)>| {
            let kept = ctx.reuse(prompt);
            read.clear();
            let (end, how) = ctx
                .generate(
                    &mut counting(read),
                    true,
                    &greedy(3),
                    &[],
                    &mut rng,
                    &mut |_, _| true,
                )
                .unwrap();
            assert_eq!(end, End::Length);
            (kept, how)
        };
        assert_eq!(run(&mut ctx, &[1, 2, 3], &mut read), (0, Read::Steps(3)));
        assert_eq!(ctx.tokens(), [1, 2, 3, 4, 5, 6]);
        // The last token of a reply that stopped at its most tokens is not
        // in the cache yet.
        assert_eq!(ctx.cached(), 5);
        // The next turn reads the rest of the reply and its own tokens.
        let turn = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(run(&mut ctx, &turn, &mut read), (5, Read::Steps(3)));
        assert_eq!(read[..3], [(6, 5), (7, 6), (8, 7)]);
        // A prompt that differs at position 2 is read from there.
        assert_eq!(run(&mut ctx, &[1, 2, 9, 9], &mut read), (2, Read::Steps(2)));
        assert_eq!(read[..2], [(9, 2), (9, 3)]);
        // The same prompt again reads its last token again for its logits.
        assert_eq!(run(&mut ctx, &[1, 2, 9, 9], &mut read), (3, Read::Steps(1)));
        assert_eq!(read[0], (9, 3));
        // A long new part is read in a prefill.
        let long: Vec<u32> = (0..20).collect();
        assert_eq!(run(&mut ctx, &long, &mut read), (0, Read::Prefill(20)));
        assert_eq!(ctx.tokens().len(), 23);
        // So is one after the tokens the cache holds, from where it ends.
        let longer: Vec<u32> = (0..43).collect();
        assert_eq!(run(&mut ctx, &longer, &mut read), (22, Read::Prefill(21)));
        assert_eq!(read[..2], [(22, 22), (23, 23)]);
        ctx.reset();
        assert_eq!((ctx.tokens().len(), ctx.cached()), (0, 0));
    }

    /// However many tokens a reply may have, it ends where the context does,
    /// and a model that takes many steps at once gets no more than fit.
    #[test]
    fn a_reply_without_a_limit_ends_with_the_context() {
        struct Next;
        impl crate::Predict for Next {
            fn logits(&mut self, _: Feed) -> Result<Vec<f64>, String> {
                Ok(vec![0.0, 1.0])
            }

            fn steps(
                &mut self,
                token: u32,
                pos: usize,
                classes: usize,
                draw: &Draw,
                rng: &mut Rng,
                steps: usize,
                each: &mut dyn FnMut(u32) -> bool,
            ) -> Result<(), String> {
                assert!(steps < 64 - pos, "{steps} steps from {pos}");
                crate::sample::host_steps(self, token, pos, classes, draw, rng, steps, each)
            }
        }
        for max in [64, usize::MAX - 2, usize::MAX] {
            let mut c = Context::new(64, 64, 2, Device::Cpu);
            c.append(&[0; 5]);
            let (end, _) = c
                .generate(
                    &mut Next,
                    true,
                    &greedy(max),
                    &[],
                    &mut Rng(0),
                    &mut |_, _| true,
                )
                .unwrap();
            assert_eq!((end, c.tokens().len()), (End::Context, 64));
        }
    }

    /// The cache keeps a prompt's tokens only up to the first picture that
    /// differs from the one in its place before, and a cut drops the
    /// pictures after it.
    #[test]
    fn another_picture_is_read_again() {
        let picture = |x: f32| Arc::new(Picture::new(1, 2, vec![x; 2]).unwrap());
        let at = |start, x| Placed {
            start,
            picture: picture(x),
        };
        let mut read = Vec::new();
        let mut c = Context::new(20, 8, 10, Device::Cpu);
        // Token 9 stands for a token of a picture.
        let prompt = [1, 9, 9, 2, 9, 9, 3];
        let mut say = |c: &mut Context, pictures: Vec<Placed>| {
            let kept = c.reuse_with(&prompt, pictures);
            c.fed = c.tokens.len();
            read.push(kept);
        };
        say(&mut c, vec![at(1, 0.5), at(4, 0.25)]);
        say(&mut c, vec![at(1, 0.5), at(4, 0.25)]);
        say(&mut c, vec![at(1, 0.5), at(4, 0.75)]);
        say(&mut c, vec![at(1, 0.25), at(4, 0.75)]);
        say(&mut c, vec![at(1, 0.25)]);
        say(&mut c, vec![]);
        assert_eq!(read, [0, 6, 4, 1, 4, 1]);
        c.reuse_with(&prompt, vec![at(1, 0.5), at(4, 0.25)]);
        c.truncate(5);
        assert_eq!(c.pictures, [at(1, 0.5)]);
    }

    /// A recurrent model goes on after the tokens it holds and starts over
    /// when one of them changes.
    #[test]
    fn a_recurrent_model_reads_a_changed_prompt_from_the_start() {
        let mut read = Vec::new();
        let mut ctx = Context::new(64, 1, 100, Device::Cpu).recurrent();
        let mut run = |prompt: &[u32]| {
            let kept = ctx.reuse(prompt);
            read.clear();
            let mut logits = counting(&mut read);
            let draw = greedy(3);
            ctx.generate(&mut logits, true, &draw, &[], &mut Rng(0), &mut |_, _| true)
                .unwrap();
            drop(logits);
            (kept, read[0], read.len())
        };
        // The last token of a reply is not read.
        assert_eq!(run(&[1, 2, 3]), (0, (1, 0), 5));
        assert_eq!(run(&[1, 2, 3, 4, 5, 6, 7]), (5, (6, 5), 4));
        assert_eq!(run(&[1, 2, 9]), (0, (1, 0), 5));
        assert_eq!(run(&[1, 2, 9]), (0, (1, 0), 5));
    }

    /// A recurrent model whose next token depends on every token before it,
    /// in order. It counts the tokens it reads.
    #[derive(Default)]
    struct Sum {
        state: u64,
        saved: [u64; SAVES],
        read: usize,
    }

    impl crate::Predict for Sum {
        fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
            let (tokens, from) = match &feed {
                Feed::Next(k, pos) => (std::slice::from_ref(k), *pos),
                Feed::Window(w, from) => (&w[*from..], *from),
            };
            if from == 0 {
                self.state = 0;
            }
            for &k in tokens {
                self.state = (self.state * 31 + u64::from(k) + 1) % 1_000_003;
            }
            self.read += tokens.len();
            let mut row = vec![0.0; 100];
            row[self.state as usize % 100] = 1.0;
            Ok(row)
        }

        fn save(&mut self, slot: usize) -> Result<bool, String> {
            self.saved[slot] = self.state;
            Ok(true)
        }

        fn restore(&mut self, slot: usize) -> Result<(), String> {
            self.state = self.saved[slot];
            Ok(())
        }
    }

    /// Runs `prompt` in `ctx` and checks the reply against that of a new
    /// model. Returns how many tokens the cache held and how many of the
    /// prompt were read.
    fn replies_as_new(ctx: &mut Context, m: &mut Sum, prompt: &[u32]) -> (usize, usize) {
        let kept = ctx.reuse(prompt);
        m.read = 0;
        let go = |ctx: &mut Context, m: &mut Sum| {
            ctx.generate(m, true, &greedy(4), &[], &mut Rng(0), &mut |_, _| true)
                .unwrap();
            ctx.tokens()[prompt.len()..].to_vec()
        };
        let got = go(ctx, m);
        // The last token of a reply is not read.
        let read = m.read - 3;
        let mut new = Context::new(1024, 256, 100, Device::Cpu).recurrent();
        new.reuse(prompt);
        assert_eq!(got, go(&mut new, &mut Sum::default()));
        (kept, read)
    }

    /// Prompts that share a long start are read from the end of it once two
    /// of them have shown where that is.
    #[test]
    fn a_recurrent_model_goes_back_to_a_saved_state() {
        let rules: Vec<u32> = (0..300).map(|i| i * 7 % 90).collect();
        let ask = |k: u32| [&rules[..], &[90 + k, k, k + 1]].concat();
        let mut ctx = Context::new(1024, 256, 100, Device::Cpu).recurrent();
        let mut m = Sum::default();
        assert_eq!(replies_as_new(&mut ctx, &mut m, &ask(0)), (0, 303));
        assert_eq!(replies_as_new(&mut ctx, &mut m, &ask(1)), (0, 303));
        for k in 2..8 {
            assert_eq!(replies_as_new(&mut ctx, &mut m, &ask(k)), (300, 3));
        }
        // A prompt that leaves the rules sooner cannot use that state, and
        // the state is gone with the tokens before it.
        let other = [&rules[..200], &[95; 40]].concat();
        assert_eq!(replies_as_new(&mut ctx, &mut m, &other), (0, 240));
        assert_eq!(replies_as_new(&mut ctx, &mut m, &ask(1)), (200, 103));
        assert_eq!(replies_as_new(&mut ctx, &mut m, &other), (200, 40));
        // A short shared start is not worth a copy.
        let short = [&rules[..40], &[95; 40]].concat();
        assert_eq!(replies_as_new(&mut ctx, &mut m, &short), (0, 80));
        assert_eq!(replies_as_new(&mut ctx, &mut m, &ask(1)), (0, 303));
    }

    /// A prompt whose end the next one is said to change is read once.
    #[test]
    fn a_recurrent_model_saves_where_the_next_prompt_leaves() {
        let mut ctx = Context::new(1024, 256, 100, Device::Cpu).recurrent();
        let mut m = Sum::default();
        let mut talk: Vec<u32> = (0..300).map(|i| i * 7 % 90).collect();
        let mut held = 0;
        for k in 0..4 {
            // The start of a reply, which the next prompt leaves out.
            let prompt = [&talk[..], &[95, 96]].concat();
            assert_eq!(ctx.reuse(&prompt), held);
            ctx.leave_at(talk.len());
            m.read = 0;
            let (_, read) = ctx
                .generate(&mut m, true, &greedy(4), &[], &mut Rng(0), &mut |_, _| true)
                .unwrap();
            assert_eq!(read, Read::Prefill(prompt.len() - held));
            assert_eq!(m.read, prompt.len() - held + 3);
            let mut new = Context::new(1024, 256, 100, Device::Cpu).recurrent();
            new.reuse(&prompt);
            new.generate(
                &mut Sum::default(),
                true,
                &greedy(4),
                &[],
                &mut Rng(0),
                &mut |_, _| true,
            )
            .unwrap();
            assert_eq!(ctx.tokens(), new.tokens());
            held = talk.len();
            talk.extend([k; 70]);
        }
    }

    /// A prompt that is asked again, or goes on after a reply that was
    /// stopped, is read from the header of the reply.
    #[test]
    fn a_recurrent_model_takes_a_prompt_again() {
        let mut ctx = Context::new(1024, 256, 100, Device::Cpu).recurrent();
        let mut m = Sum::default();
        let mut talk: Vec<u32> = (0..300).map(|i| i * 7 % 90).collect();
        let header = [95, 96, 97];
        let mut ask = |talk: &[u32]| {
            let prompt = [talk, &header].concat();
            let held = ctx.reuse(&prompt);
            ctx.reply_at(talk.len());
            ctx.read_new(&mut m).unwrap();
            assert_eq!(ctx.tokens(), prompt);
            held
        };
        assert_eq!(ask(&talk), 0);
        for k in 0..4 {
            // The same prompt, one with a message more and one that keeps the
            // reply, however short they are.
            assert_eq!(ask(&talk), talk.len());
            let held = talk.len();
            talk.extend([k; 9]);
            assert_eq!(ask(&talk), held);
            talk.extend(header);
            let held = talk.len();
            talk.extend([k; 9]);
            assert_eq!(ask(&talk), held);
        }
    }

    /// Random prompts that branch from one another get the reply of a new
    /// model, whichever states were saved, dropped or used before.
    #[test]
    fn saved_states_never_change_a_reply() {
        let mut rng = Rng(7);
        let mut below = |n: usize| (rng.next_u64() % n as u64) as usize;
        let mut ctx = Context::new(1024, 256, 100, Device::Cpu).recurrent();
        let mut m = Sum::default();
        let text: Vec<u32> = (0..800).map(|_| below(90) as u32).collect();
        let mut kept = 0;
        for _ in 0..500 {
            // More places to branch at than there are slots.
            let mut p = text[..100 * (1 + below(8))].to_vec();
            p.extend((0..1 + below(150)).map(|_| below(90) as u32));
            kept += usize::from(replies_as_new(&mut ctx, &mut m, &p).0 > 0);
        }
        assert!(kept > 50, "only {kept} prompts used a saved state");
    }

    /// A model with a KV cache: it holds the token at each position, and
    /// its logits depend on every token that the cache holds up to the last
    /// one. It counts the tokens it reads and the positions it copies.
    #[derive(Default)]
    struct Held {
        cache: Vec<u32>,
        parked: Vec<Option<Vec<u32>>>,
        read: usize,
        /// The positions that were copied, and the most bytes that the
        /// copies took at once.
        copied: usize,
        most: usize,
    }

    impl crate::Predict for Held {
        fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
            let (tokens, from) = match &feed {
                Feed::Next(k, pos) => (std::slice::from_ref(k), *pos),
                Feed::Window(w, from) => (&w[*from..], *from),
            };
            self.cache
                .resize(self.cache.len().max(from + tokens.len()), 0);
            self.cache[from..from + tokens.len()].copy_from_slice(tokens);
            self.read += tokens.len();
            let state = self.cache[..from + tokens.len()]
                .iter()
                .fold(0, |s, &k| (s * 31 + u64::from(k) + 1) % 1_000_003);
            let mut row = vec![0.0; 100];
            row[state as usize % 100] = 1.0;
            Ok(row)
        }

        fn show(&mut self, _: &[Placed]) -> Result<(), String> {
            Ok(())
        }

        fn parks(&self, n: usize, _: usize) -> usize {
            4 * n
        }

        fn park(&mut self, slot: usize, from: usize, n: usize, _: usize) -> Result<(), String> {
            self.parked.resize(self.parked.len().max(slot + 1), None);
            let copy = self.parked[slot].get_or_insert_default();
            copy.truncate(from);
            assert_eq!(copy.len(), from, "slot {slot} holds too few positions");
            copy.extend(&self.cache[from..n]);
            self.copied += n - from;
            let held: usize = self.parked.iter().flatten().map(Vec::len).sum();
            self.most = self.most.max(4 * held);
            Ok(())
        }

        fn fetch(&mut self, slot: usize, n: usize) -> Result<(), String> {
            let copy = self.parked[slot].as_ref().ok_or("an empty slot")?;
            self.cache[..n].copy_from_slice(&copy[..n]);
            Ok(())
        }

        fn free(&mut self, slot: usize) {
            self.parked[slot] = None;
        }
    }

    /// Runs `prompt` as the next turn in `ctx` and gives its reply of 4
    /// tokens, after a check that a model which read nothing else gives the
    /// same, and how many tokens of the prompt were read.
    fn turn(ctx: &mut Context, m: &mut Held, prompt: &[u32]) -> (Vec<u32>, usize) {
        ctx.turn(m, prompt, 0, Vec::new()).unwrap();
        m.read = 0;
        let go = |ctx: &mut Context, m: &mut Held| {
            ctx.generate(m, true, &greedy(4), &[], &mut Rng(0), &mut |_, _| true)
                .unwrap();
            ctx.tokens()[prompt.len()..].to_vec()
        };
        let got = go(ctx, m);
        let read = m.read - 3;
        let mut alone = Context::new(4096, 256, 100, Device::Cpu);
        alone.reuse(prompt);
        assert_eq!(got, go(&mut alone, &mut Held::default()));
        (got, read)
    }

    /// Two conversations that take turns each read only their new tokens,
    /// though they share a start, and without room for a copy all but that
    /// start.
    #[test]
    fn conversations_that_take_turns_keep_their_caches() {
        let start: Vec<u32> = (0..20).collect();
        for (room, again) in [(1 << 20, false), (0, true)] {
            let mut ctx = Context::new(4096, 256, 100, Device::Cpu).with_room(room);
            let mut m = Held::default();
            let mut talks = [
                [&start[..], &[50; 200]].concat(),
                [&start[..], &[60; 300]].concat(),
            ];
            for round in 0..3 {
                for talk in &mut talks {
                    let (reply, read) = turn(&mut ctx, &mut m, talk);
                    let all = talk.len() - if round == 0 && talk[20] == 50 { 0 } else { 20 };
                    // The last token of the reply and 3 new ones.
                    let new = if round == 0 { all } else { 4 };
                    assert_eq!(read, if again { all } else { new }, "round {round}");
                    talk.extend(reply);
                    talk.extend([70 + round, 71, 72]);
                }
            }
            // Each position is copied once, not at every turn.
            let all = talks[0].len() + talks[1].len();
            assert!(if again {
                m.copied == 0
            } else {
                (1..all).contains(&m.copied)
            });
        }
    }

    /// A prompt that holds the last reply in other tokens goes on with the
    /// conversation, and so does one that asks for another reply. Neither
    /// is worth a copy.
    #[test]
    fn a_changed_reply_is_not_another_conversation() {
        let mut ctx = Context::new(4096, 256, 100, Device::Cpu).with_room(1 << 20);
        let mut m = Held::default();
        let asked: Vec<u32> = (0..90).collect();
        ctx.turn(&mut m, &asked, 0, Vec::new()).unwrap();
        let draw = greedy(80);
        ctx.generate(&mut m, true, &draw, &[], &mut Rng(0), &mut |_, _| true)
            .unwrap();
        assert_eq!(turn(&mut ctx, &mut m, &asked).1, 1);
        let next = [&asked[..], &[99; 70]].concat();
        assert_eq!(turn(&mut ctx, &mut m, &next).1, 70);
        assert_eq!(m.copied, 0);
    }

    /// A prompt that is only the start of a conversation does not hand the
    /// copy of that conversation to the next one.
    #[test]
    fn a_short_prompt_does_not_lose_a_copy() {
        let mut ctx = Context::new(4096, 256, 100, Device::Cpu).with_room(1 << 20);
        let mut m = Held::default();
        let talk = [50; 1000];
        for prompt in [&talk[..], &[60; 200], &talk, &talk[..10], &[70; 300]] {
            turn(&mut ctx, &mut m, prompt);
        }
        assert_eq!(turn(&mut ctx, &mut m, &talk).1, 1);
    }

    /// An agent that starts with the first message of another conversation
    /// does not push it out: that one goes on from a copy.
    #[test]
    fn the_same_first_message_keeps_the_longer_conversation() {
        let mut ctx = Context::new(4096, 256, 100, Device::Cpu).with_room(1 << 20);
        let mut m = Held::default();
        let first = [50; 200];
        let mut talk = first.to_vec();
        for k in 0..3 {
            let (reply, _) = turn(&mut ctx, &mut m, &talk);
            talk.extend(reply);
            talk.extend([70 + k; 100]);
        }
        turn(&mut ctx, &mut m, &first);
        let (_, read) = turn(&mut ctx, &mut m, &talk);
        assert_eq!(read, 101);
    }

    /// The copies parked longest ago are freed when the room is full, and
    /// their conversations are read again.
    #[test]
    fn copies_take_no_more_than_the_room() {
        let talk = |k: u32| vec![k; 100];
        // Room for the copies of two conversations of 100 tokens and a
        // reply.
        let mut ctx = Context::new(4096, 256, 100, Device::Cpu).with_room(2 * 4 * 104);
        let mut m = Held::default();
        for k in 0..4 {
            assert_eq!(turn(&mut ctx, &mut m, &talk(k)).1, 100);
            assert!(m.parked.iter().flatten().count() <= 2);
        }
        // The last one is in the cache and the two before it are parked.
        // The copy of the last one then takes the place of the older.
        assert_eq!(turn(&mut ctx, &mut m, &talk(2)).1, 1);
        assert_eq!(turn(&mut ctx, &mut m, &talk(3)).1, 1);
        assert_eq!(turn(&mut ctx, &mut m, &talk(1)).1, 100);
        assert_eq!(turn(&mut ctx, &mut m, &talk(0)).1, 100);
        assert!(m.most <= 2 * 4 * 104, "the copies took {} bytes", m.most);
    }

    /// With room for one copy and not for two, making a copy does not push
    /// out the one that the prompt goes on with, so one of two conversations
    /// that take turns reads only its new tokens.
    #[test]
    fn a_copy_that_a_prompt_needs_stays() {
        let mut ctx = Context::new(4096, 256, 100, Device::Cpu).with_room(4 * 350);
        let mut m = Held::default();
        let mut talks = [vec![50; 200], vec![60; 200]];
        let mut reads = [Vec::new(), Vec::new()];
        for round in 0..5 {
            for (talk, reads) in talks.iter_mut().zip(&mut reads) {
                let (reply, read) = turn(&mut ctx, &mut m, talk);
                reads.push(read);
                talk.extend(reply);
                talk.extend([70 + round, 71, 72]);
            }
        }
        let few = reads.iter().filter(|r| r[1..].iter().all(|&n| n == 4));
        assert_eq!(few.count(), 1, "{reads:?}");
        assert!(m.most <= 4 * 350, "the copies took {} bytes", m.most);
    }

    /// Another conversation in between, one with a picture too, does not
    /// change how many tokens the cache holds for each prompt, not after a
    /// reply that was written again and shorter and not after a step that
    /// failed.
    #[test]
    fn turns_find_in_the_cache_what_one_alone_finds() {
        let run = |between: Option<Vec<Placed>>| {
            let mut ctx = Context::new(4096, 256, 100, Device::Cpu).with_room(1 << 20);
            let mut m = Held::default();
            let mut held = Vec::new();
            let mut prompt = vec![50; 200];
            // The most tokens of each reply, or 0 for a step that fails.
            for (k, max) in [12, 4, 12, 0, 12, 4, 12].into_iter().enumerate() {
                held.push(ctx.turn(&mut m, &prompt, 0, Vec::new()).unwrap());
                let mut fails = |_: Feed| Err("no".to_string());
                let model: &mut Logits = if max == 0 { &mut fails } else { &mut m };
                let draw = greedy(max);
                let done = ctx.generate(model, true, &draw, &[], &mut Rng(0), &mut |_, _| true);
                assert_eq!(done.is_err(), max == 0);
                if k % 2 == 1 {
                    prompt = [ctx.tokens(), &[70 + k as u32; 100]].concat();
                }
                // The next turn follows at once after every other.
                if let Some(pictures) = between.as_ref().filter(|_| k % 2 == 0) {
                    (ctx.turn(&mut m, &[60; 200], 0, pictures.clone())).unwrap();
                    ctx.generate(&mut m, true, &draw, &[], &mut Rng(0), &mut |_, _| true)
                        .unwrap();
                }
            }
            held
        };
        let picture = Placed {
            start: 1,
            picture: Arc::new(Picture::new(1, 2, vec![0.5; 2]).unwrap()),
        };
        let alone = run(None);
        assert_eq!(run(Some(vec![])), alone, "after a text");
        assert_eq!(run(Some(vec![picture])), alone, "after a picture");
    }

    /// After a step that failed nothing is taken from the cache.
    #[test]
    fn a_failed_step_drops_the_saved_states() {
        let rules = [3; 300];
        let ask = |k: u32| [&rules[..], &[90 + k]].concat();
        let mut ctx = Context::new(1024, 256, 100, Device::Cpu).recurrent();
        let mut m = Sum::default();
        for k in 0..2 {
            replies_as_new(&mut ctx, &mut m, &ask(k));
        }
        assert_eq!(ctx.reuse(&ask(2)), 300);
        let mut fails = |_: Feed| Err("no".to_string());
        ctx.generate(
            &mut fails,
            true,
            &greedy(1),
            &[],
            &mut Rng(0),
            &mut |_, _| true,
        )
        .unwrap_err();
        assert_eq!(replies_as_new(&mut ctx, &mut m, &ask(3)), (0, 301));
    }

    /// A few new tokens are read one at a time and more in chunks. On Metal
    /// and CUDA, where a chunk takes as long as fewer steps, chunks start
    /// sooner, but a first prompt of 13 tokens is still read one at a time.
    #[test]
    fn chunks_start_where_they_are_faster() {
        use Device::{Cpu, Cuda, CudaEmulated, Metal};
        for (device, chunk, most) in [
            (Cpu, 256, 64),
            (Metal, 256, 32),
            (Cuda, 256, 32),
            (CudaEmulated, 256, 32),
            (Cpu, 1024, 256),
            (Cuda, 1024, 128),
        ] {
            let how = |cached: usize, new: usize| {
                let mut ctx = Context::new(4096, chunk, 100, device);
                ctx.append(&vec![1; cached + new]);
                ctx.fed = cached;
                let mut read = Vec::new();
                let r = ctx.generate(
                    &mut counting(&mut read),
                    true,
                    &greedy(1),
                    &[],
                    &mut Rng(0),
                    &mut |_, _| true,
                );
                assert_eq!(read.len(), new);
                r.unwrap().1
            };
            for cached in [0, 190] {
                for n in [1, 13, most] {
                    assert_eq!(how(cached, n), Read::Steps(n), "{device:?} by {chunk}");
                }
                for n in [most + 1, chunk, chunk + 1, 2 * chunk + 1] {
                    assert_eq!(how(cached, n), Read::Prefill(n), "{device:?} by {chunk}");
                }
            }
        }
    }

    /// With a short prefill of 64 tokens, a prompt is read in chunks from
    /// 9 new tokens on a GPU and from 22 on a CPU, whatever the long prefill
    /// reads at once. A Mac's CPU starts at 17.
    #[test]
    fn a_short_prefill_reads_short_prompts() {
        let cpu = if cfg!(target_os = "macos") { 16 } else { 21 };
        for (device, most, chunk) in [
            (Device::Metal, 8, 256),
            (Device::Metal, 8, 1024),
            (Device::Cpu, cpu, 256),
            (Device::Cpu, cpu, 1024),
        ] {
            let how = |new: usize| {
                let mut ctx = Context::new(4096, chunk, 100, device).with_short(64, device);
                ctx.append(&vec![1; 190 + new]);
                ctx.fed = 190;
                let mut read = Vec::new();
                let r = ctx.generate(
                    &mut counting(&mut read),
                    true,
                    &greedy(1),
                    &[],
                    &mut Rng(0),
                    &mut |_, _| true,
                );
                r.unwrap().1
            };
            for n in [1, 5, most] {
                assert_eq!(how(n), Read::Steps(n), "{device:?}: {n} by {chunk}");
            }
            for n in [most + 1, 64, 65, 128, chunk, chunk + 1] {
                assert_eq!(how(n), Read::Prefill(n), "{device:?}: {n} by {chunk}");
            }
        }
    }

    /// A reply stops at a stop token, which it leaves out, when the
    /// caller says so, and where it fills the context.
    #[test]
    fn a_reply_stops_where_it_should() {
        let mut read = Vec::new();
        let mut rng = Rng(0);
        let mut ctx = Context::new(64, 64, 100, Device::Cpu);
        ctx.append(&[1]);
        let mut logits = counting(&mut read);
        let r = ctx.generate(
            &mut logits,
            true,
            &greedy(10),
            &[4],
            &mut rng,
            &mut |_, _| true,
        );
        assert_eq!(r, Ok((End::Stop, Read::Steps(1))));
        assert_eq!(ctx.tokens(), [1, 2, 3]);
        ctx.append(&[3]);
        let r = ctx.generate(
            &mut logits,
            true,
            &greedy(10),
            &[],
            &mut rng,
            &mut |k, _| k < 5,
        );
        assert_eq!(r.unwrap().0, End::Stop);
        assert_eq!(ctx.tokens(), [1, 2, 3, 3, 4, 5]);
        let mut ctx = Context::new(4, 4, 100, Device::Cpu);
        ctx.append(&[1, 2]);
        let r = ctx.generate(
            &mut logits,
            true,
            &greedy(10),
            &[],
            &mut rng,
            &mut |_, _| true,
        );
        assert_eq!(r.unwrap().0, End::Context);
        assert_eq!(ctx.tokens(), [1, 2, 3, 4]);
        let r = ctx.generate(
            &mut logits,
            true,
            &greedy(10),
            &[],
            &mut rng,
            &mut |_, _| true,
        );
        assert_eq!(
            r,
            Err("the conversation takes 4 tokens, and the model reads at most 3".into())
        );
    }

    /// The logits come with each token only when asked for, and the reply
    /// and the tokens the model reads are the same with them.
    #[test]
    fn gives_the_logits_of_each_token() {
        let run = |temperature: f64, logits: bool| {
            let mut read = Vec::new();
            let mut ctx = Context::new(8, 8, 50, Device::Cpu);
            ctx.append(&[1, 2]);
            let draw = Draw {
                logits,
                ..Draw::new(temperature, 10)
            };
            let mut got = Vec::new();
            let end = ctx.generate(
                &mut counting(&mut read),
                true,
                &draw,
                &[7],
                &mut Rng(0),
                &mut |k, row| {
                    assert_eq!(row.is_some(), logits);
                    if let Some(row) = row {
                        // The model has 100 classes, of which it draws 50.
                        assert_eq!(row.len(), 50);
                        got.push(row.iter().position(|&l| l == 1.0).unwrap() as u32);
                    }
                    assert!(k < 50);
                    true
                },
            );
            (end, ctx.tokens().to_vec(), ctx.cached(), got, read)
        };
        let (end, tokens, cached, none, read) = run(0.0, false);
        let with = run(0.0, true);
        assert_eq!(with, (end, tokens, cached, vec![3, 4, 5, 6], read));
        assert!(none.is_empty());
        // Tokens that are drawn and not the most likely come with the same
        // logits.
        let (end, tokens, cached, _, read) = run(1.0, false);
        let with = run(1.0, true);
        assert_eq!(
            (with.0, with.1, with.2, with.4),
            (end, tokens, cached, read)
        );
    }

    /// The share of 20,000 draws of each of four tokens with `draw`.
    fn shares(draw: Draw) -> Vec<f64> {
        let mut rng = Rng(3);
        // Probabilities 0.4, 0.3, 0.2 and 0.1 for tokens 3, 0, 1 and 2.
        let logits = [0.3f64.ln(), 0.2f64.ln(), 0.1f64.ln(), 0.4f64.ln()];
        let mut counts = [0; 4];
        for _ in 0..20_000 {
            counts[draw.pick(&logits, &mut rng)] += 1;
        }
        counts.iter().map(|&c| c as f64 / 20_000.0).collect()
    }

    fn close(got: Vec<f64>, want: [f64; 4]) {
        let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.015);
        assert!(near, "{got:?}, want {want:?}");
    }

    #[test]
    fn draws_from_the_tokens_that_pass_the_filters() {
        let d = Draw::new(1.0, 1);
        close(shares(d), [0.3, 0.2, 0.1, 0.4]);
        close(
            shares(Draw { top_k: 2, ..d }),
            [3.0 / 7.0, 0.0, 0.0, 4.0 / 7.0],
        );
        // 0.4 + 0.3 is less than 0.75, so 0.2 is kept too.
        close(
            shares(Draw { top_p: 0.75, ..d }),
            [1.0 / 3.0, 2.0 / 9.0, 0.0, 4.0 / 9.0],
        );
        // 0.1 is less than 0.45 times 0.4, and 0.2 is more.
        close(
            shares(Draw { min_p: 0.45, ..d }),
            [1.0 / 3.0, 2.0 / 9.0, 0.0, 4.0 / 9.0],
        );
        close(shares(Draw { min_p: 1.0, ..d }), [0.0, 0.0, 0.0, 1.0]);
        // Top-p counts only the tokens that top-k keeps.
        let both = Draw {
            top_k: 3,
            top_p: 0.75,
            ..d
        };
        close(shares(both), [3.0 / 7.0, 0.0, 0.0, 4.0 / 7.0]);
        // With every token it draws as `pick` with the same generator.
        let logits = [0.5, 0.1, 2.0];
        let (mut a, mut b) = (Rng(5), Rng(5));
        for _ in 0..100 {
            assert_eq!(d.pick(&logits, &mut a), pick(&logits, 1.0, &mut b));
        }
    }

    /// A model that computes no finite number still gives a token.
    #[test]
    fn draws_a_token_from_logits_that_are_not_numbers() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        let d = Draw::new(1.0, 1);
        let filters = [
            d,
            Draw { top_k: 2, ..d },
            Draw { top_p: 0.5, ..d },
            Draw { min_p: 0.5, ..d },
        ];
        for draw in filters {
            for logits in [[nan; 3], [inf; 3], [-inf; 3]] {
                assert_eq!(draw.pick(&logits, &mut Rng(1)), 0);
            }
            assert_eq!(draw.pick(&[nan, 1.0, nan], &mut Rng(1)), 1);
            assert!(draw.pick(&[inf, 1.0, nan], &mut Rng(1)) < 3);
        }
    }
}
/// Random turns of conversations that branch from one another, with a
/// model that can fail.
#[cfg(test)]
mod turns {
    use super::*;

    /// A model with a KV cache as `Held` of the tests above: its logits
    /// depend on every token that the cache holds up to the last one. It can
    /// fail once, and then leaves other tokens in the cache.
    #[derive(Default)]
    struct Flaky {
        cache: Vec<u32>,
        parked: Vec<Option<Vec<u32>>>,
        fail_in: Option<usize>,
        copies: usize,
        fetches: usize,
        /// The most bytes that the copies took at once.
        peak: usize,
        read: usize,
        /// The tokens that the state of a recurrent model has read, in order,
        /// and the copies of it.
        state: Option<Vec<u32>>,
        saved: Vec<Vec<u32>>,
    }

    impl crate::Predict for Flaky {
        fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
            let (tokens, from) = match &feed {
                Feed::Next(k, pos) => (std::slice::from_ref(k), *pos),
                Feed::Window(w, from) => (&w[*from..], *from),
            };
            self.cache
                .resize(self.cache.len().max(from + tokens.len()), 0);
            if let Some(n) = self.fail_in {
                if n == 0 {
                    self.fail_in = None;
                    self.cache[from..from + tokens.len()].fill(12345);
                    self.state = self.state.as_ref().map(|_| vec![12345]);
                    return Err("flaky".into());
                }
                self.fail_in = Some(n - 1);
            }
            self.cache[from..from + tokens.len()].copy_from_slice(tokens);
            self.read += tokens.len();
            if let Some(state) = &mut self.state {
                if from == 0 {
                    state.clear();
                }
                assert_eq!(state.len(), from, "a recurrent model goes on");
                state.extend(tokens);
            }
            let state = self.cache[..from + tokens.len()]
                .iter()
                .chain(self.state.iter().flatten())
                .fold(0, |s, &k| (s * 31 + u64::from(k) + 1) % 1_000_003);
            let mut row = vec![0.0; 100];
            row[state as usize % 100] = 1.0;
            row[(state / 100) as usize % 100] += 0.5;
            Ok(row)
        }

        fn save(&mut self, slot: usize) -> Result<bool, String> {
            let Some(state) = &self.state else {
                return Ok(false);
            };
            self.saved
                .resize(self.saved.len().max(slot + 1), Vec::new());
            self.saved[slot] = state.clone();
            Ok(true)
        }

        fn restore(&mut self, slot: usize) -> Result<(), String> {
            self.state = Some(self.saved[slot].clone());
            Ok(())
        }

        fn keep_saves(&mut self, slots: &[usize]) {
            crate::sample::free_others(&mut self.saved, slots);
        }

        fn parks(&self, n: usize, _: usize) -> usize {
            4 * n
        }

        fn park(&mut self, slot: usize, from: usize, n: usize, _: usize) -> Result<(), String> {
            self.parked.resize(self.parked.len().max(slot + 1), None);
            let copy = self.parked[slot].get_or_insert_default();
            copy.truncate(from);
            assert_eq!(copy.len(), from, "slot {slot} holds too few positions");
            copy.extend(&self.cache[from..n]);
            self.copies += 1;
            let held = self.parked.iter().flatten().map(|c| 4 * c.len()).sum();
            self.peak = self.peak.max(held);
            Ok(())
        }

        fn fetch(&mut self, slot: usize, n: usize) -> Result<(), String> {
            let copy = self.parked[slot].as_ref().ok_or("an empty slot")?;
            self.cache[..n].copy_from_slice(&copy[..n]);
            self.fetches += 1;
            Ok(())
        }

        fn free(&mut self, slot: usize) {
            self.parked[slot] = None;
        }
    }

    #[derive(Clone, Debug)]
    struct Ask {
        prompt: Vec<u32>,
        /// The tokens at its end that the next prompt may leave out.
        block: usize,
        draw: Draw,
        stops: Vec<u32>,
        seed: u64,
        /// `on_token` returns false at this token of the reply, from 1.
        quit: usize,
    }

    type Got = Result<(End, Vec<u32>, Vec<u64>), String>;

    fn ask(ctx: &mut Context, m: &mut Flaky, a: &Ask, turn: bool) -> Got {
        if turn {
            ctx.turn(m, &a.prompt, a.block, Vec::new())?;
        } else {
            ctx.reuse(&a.prompt);
        }
        let mut bits = Vec::new();
        let mut n = 0;
        let (end, _) = ctx.generate(
            m,
            true,
            &a.draw,
            &a.stops,
            &mut Rng(a.seed),
            &mut |_, row| {
                if let Some(r) = row {
                    bits.extend(r.iter().map(|v| v.to_bits()));
                }
                n += 1;
                n != a.quit
            },
        )?;
        assert_eq!(ctx.tokens()[..a.prompt.len()], a.prompt[..]);
        Ok((end, ctx.tokens()[a.prompt.len()..].to_vec(), bits))
    }

    /// Runs `a` as the next turn and checks it against a new model, and the
    /// copies against the room.
    fn check(ctx: &mut Context, m: &mut Flaky, a: &Ask, log: &str) -> Got {
        let failing = m.fail_in.is_some();
        let got = ask(ctx, m, a, true);
        let held: usize = m.parked.iter().flatten().map(|c| 4 * c.len()).sum();
        assert!(
            held <= ctx.room,
            "{held} bytes in a room of {}\n{log}",
            ctx.room
        );
        let live = m.parked.iter().flatten().count();
        assert_eq!(live, ctx.parked.len(), "copies that leak\n{log}");
        let sum: usize = ctx.parked.iter().map(|p| 4 * p.tokens.len()).sum();
        assert_eq!(sum, held, "{log}");
        assert!(m.peak <= ctx.room, "a peak of {} bytes\n{log}", m.peak);
        // Those of each conversation and those of the one that ran.
        let states = m.saved.iter().filter(|s| !s.is_empty()).count();
        assert!(states <= SAVES * (live + 1), "{states} states\n{log}");
        if failing && m.fail_in.is_none() {
            assert_eq!(got, Err("flaky".into()), "{log}");
            return got;
        }
        m.fail_in = None;
        let mut alone = Context::new(ctx.t, ctx.chunk, 100, Device::Cpu);
        let mut new = Flaky::default();
        if ctx.recurrent {
            alone = alone.recurrent();
            new.state = Some(Vec::new());
        }
        let want = ask(&mut alone, &mut new, a, false);
        assert_eq!(got, want, "room {} t {}\n{log}", ctx.room, ctx.t);
        got
    }

    fn random(seed: u64, contexts: usize, turns: usize, recurrent: bool) -> (usize, usize, usize) {
        let mut rng = Rng(seed);
        let mut below = |n: usize| (rng.next_u64() % n as u64) as usize;
        let (mut copies, mut fetches, mut rounds) = (0, 0, 0);
        for _ in 0..contexts {
            let t = [100, 200, 300, 1000][below(4)];
            let chunk = [8, 64, 256][below(3)];
            let room = [0, 1, 3, 255, 256, 260, 400, 700, 1000, 3000, 1 << 20][below(11)];
            let alphabet = [2, 5, 90][below(3)];
            let mut ctx = Context::new(t, chunk, 100, Device::Cpu).with_room(room);
            let mut m = Flaky::default();
            if recurrent {
                ctx = ctx.recurrent();
                m.state = Some(Vec::new());
            }
            let mut log = String::new();
            // Each conversation: its last prompt and that with its reply.
            let mut talks: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
            for _ in 0..turns {
                let tokens = |below: &mut dyn FnMut(usize) -> usize, n: usize| {
                    (0..n).map(|_| below(alphabet) as u32).collect::<Vec<u32>>()
                };
                let few_or_many = |below: &mut dyn FnMut(usize) -> usize| match below(3) {
                    0 => 1 + below(5),
                    1 => 60 + below(10),
                    _ => 65 + below(120),
                };
                let k = below(talks.len().max(1));
                let op = if talks.is_empty() { 9 } else { below(10) };
                let mut new = false;
                let prompt = match op {
                    // Goes on.
                    0..=2 => {
                        let n = few_or_many(&mut below);
                        [&talks[k].1[..], &tokens(&mut below, n)].concat()
                    }
                    // The same prompt again.
                    3 => talks[k].0.clone(),
                    // A strict prefix, down to one token or none.
                    4 => {
                        let n = match below(4) {
                            0 => below(3).min(talks[k].1.len()),
                            _ => below(talks[k].1.len() + 1),
                        };
                        talks[k].1[..n].to_vec()
                    }
                    // A branch, in the conversation or as a new one.
                    5 | 6 => {
                        new = op == 6;
                        let at = below(talks[k].1.len() + 1);
                        let n = few_or_many(&mut below);
                        [&talks[k].1[..at], &tokens(&mut below, n)].concat()
                    }
                    // The last reply in other tokens.
                    7 => {
                        let n = few_or_many(&mut below);
                        [&talks[k].0[..], &tokens(&mut below, n)].concat()
                    }
                    // One that fills the context or nearly.
                    8 => {
                        let n = t - below(4).min(t) + below(2);
                        let mut p = talks[k].1.clone();
                        let more = tokens(&mut below, n.saturating_sub(p.len()));
                        p.extend(more);
                        p.truncate(n);
                        p
                    }
                    _ => {
                        new = true;
                        let n = 1 + below(250);
                        tokens(&mut below, n)
                    }
                };
                let draw = Draw {
                    logits: below(2) == 0,
                    top_k: [0, 0, 3][below(3)],
                    ..Draw::new([0.0, 0.8, 1.5][below(3)], [1, 2, 5, 12, 80, 2000][below(6)])
                };
                let a = Ask {
                    prompt,
                    block: [0, 0, 4, 300][below(4)],
                    draw,
                    stops: (0..below(3)).map(|_| below(100) as u32).collect(),
                    seed: below(1000) as u64,
                    quit: [0, 1, 2, 7][below(4)],
                };
                if below(12) == 0 {
                    m.fail_in = Some(below(6));
                }
                log += &format!(
                    "turn(len {} max {} temp {} logits {} quit {} stops {:?} seed {} fail {:?}) {:?}\n",
                    a.prompt.len(),
                    a.draw.max,
                    a.draw.temperature,
                    a.draw.logits,
                    a.quit,
                    a.stops,
                    a.seed,
                    m.fail_in,
                    a.prompt
                );
                let got = check(&mut ctx, &mut m, &a, &log);
                rounds += 1;
                let all = match got {
                    Ok((_, reply, _)) => [&a.prompt[..], &reply].concat(),
                    Err(_) => a.prompt.clone(),
                };
                if new || talks.is_empty() {
                    if talks.len() < 6 {
                        talks.push((a.prompt, all));
                    } else {
                        let at = below(talks.len());
                        talks[at] = (a.prompt, all);
                    }
                } else {
                    talks[k] = (a.prompt, all);
                }
            }
            copies += m.copies;
            fetches += m.fetches;
        }
        (copies, fetches, rounds)
    }

    #[test]
    fn random_turns_get_the_reply_of_a_new_model() {
        for seed in 1..=8 {
            let (copies, fetches, rounds) = random(seed, 60, 150, seed > 4);
            assert!(copies > 100 && fetches > 50 && rounds > 1000, "seed {seed}");
        }
    }
}
