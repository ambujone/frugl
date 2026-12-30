//! The chats of a server on the disk, so that it goes on with them after a
//! restart and does not read them again.
//!
//! A file holds one chat: its tokens, what the KV cache holds of them and the
//! states that a model with a running state or a sliding window goes back to.
//! It is a row of parts. Each has a head and then the bytes of its positions,
//! of at most about [`PART`]. A chat that goes on adds parts. One that changed at an
//! earlier position adds a part that starts there and takes the place of what
//! followed it. Only what was written to its end is used, so the model goes on
//! from a state that it had after a reply.
//!
//! What a file says is used only if all of it fits:
//!
//! - The first head holds the key of the model (see [`crate::Predict::key`]):
//!   its weights with their LoRA, its context, the code of its kernels and
//!   the build of frugl. Another model has another key.
//! - Each head holds the sum of the head before it, so a part follows only
//!   the part that it was written after.
//! - The head is written after the bytes that it speaks of. A server that is
//!   killed in between leaves a part without a head, which nobody reads.
//! - Each head, the positions of each part and each state have a sum, in which
//!   any one changed word shows.
//!
//! A file with a wrong sum is deleted and the chat is read again.
//!
//! Servers that share the folder never write to the same file: one that goes
//! on with a file of another process first gives it a new name, or starts one of
//! its own if the other wrote more since.

use crate::kv::Kv;
use crate::{io_message, sys};
use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// About the bytes of positions in one part. A server that a request stops in
/// the middle of a chat goes on after the last whole part.
const PART: usize = if cfg!(test) { 1 << 8 } else { 32 << 20 };

/// The most files in the folder, so that what a server knows of them takes
/// little memory.
const FILES: usize = 256;

/// The most bytes that are read or written at once.
const PIECE: usize = if cfg!(test) { 40 } else { 4 << 20 };

/// How long a file without a whole chat stays, as another server may write it.
const HALF: Duration = Duration::from_secs(3600);

/// What stays free on the disk.
const SPARE: u64 = 2 << 30;

const MAGIC: u64 = u64::from_le_bytes(*b"frugl kv");
const EXT: &str = ".chat";

/// The words of a head before those of its saves.
const WORDS: usize = 12;
/// The words of a head for each save.
const SAVE: usize = 4;

/// What a model holds of a chat.
pub struct Held<'a> {
    /// The blocks of the caches that hold a value at every position, and the
    /// bytes of one position in each.
    pub blocks: Vec<(usize, &'a mut [u8])>,
    /// The states that hold anything else (see [`crate::Predict::save`]). Empty
    /// in a copy of a chat whose last state is one of `saved`.
    pub running: Vec<&'a mut [u8]>,
    /// The bytes of `running` in the model.
    pub state: usize,
    /// The copies of `running`, by slot.
    pub saved: &'a mut Vec<Vec<Vec<u8>>>,
}

impl Held<'_> {
    /// The bytes of the caches at one position.
    fn each(&self) -> usize {
        self.blocks.iter().map(|b| b.0).sum()
    }

    /// The bytes of the positions from `from` to `to`, in pieces.
    fn positions(&mut self, from: usize, to: usize) -> impl Iterator<Item = &mut [u8]> {
        (self.blocks.iter_mut())
            .flat_map(move |(bytes, b)| b[from * *bytes..to * *bytes].chunks_mut(PIECE))
    }
}

/// A chat as the model holds it.
pub struct Chat {
    pub tokens: Vec<u32>,
    /// The most tokens that the model had read.
    pub top: usize,
    /// The tokens of its last prompt that the next one holds too.
    pub asked: usize,
    /// The saved states: the slot and the tokens before each, and whether it is
    /// one of the end of the last prompt.
    pub saves: Vec<(usize, usize, bool)>,
}

/// Where a state lies in a file.
#[derive(Copy, Clone, PartialEq, Debug)]
struct State {
    /// The tokens before it.
    n: usize,
    ended: bool,
    at: u64,
    sum: u64,
}

/// The file that holds the start of a chat with the bits that the model holds.
#[derive(Clone, Debug)]
pub struct Link {
    id: u64,
    /// The sum of the last head that this chat wrote or read.
    last: u64,
    /// How many of the first positions are the same.
    pub n: usize,
    saves: Vec<State>,
}

impl Link {
    /// Says that the state after `n` tokens is saved anew.
    pub fn saved(&mut self, n: usize) {
        self.saves.retain(|s| s.n != n);
    }
}

#[derive(Clone, Debug)]
struct Part {
    from: usize,
    to: usize,
    at: u64,
    sum: u64,
    /// The sum of its head.
    head: u64,
}

/// A file of this model.
#[derive(Clone, Debug)]
struct Entry {
    id: u64,
    /// Whether this process gave it its name.
    own: bool,
    parts: Vec<Part>,
    end: u64,
    tokens: Vec<u32>,
    top: usize,
    asked: usize,
    saves: Vec<State>,
    /// The states after all tokens, if the last part has them.
    live: Option<State>,
    /// Whether the last part ends the chat that was written.
    done: bool,
    /// If not, the file as it was before that chat, if it held one.
    before: Option<Box<Entry>>,
    /// The bytes of the file when it was read.
    size: u64,
    /// The file that holds the chat until this one does.
    old: Option<u64>,
}

/// The folder of the chats and what is known of its files.
#[derive(Clone, Debug)]
pub struct Shelf {
    dir: PathBuf,
    key: u64,
    /// The most bytes that the files in the folder take together.
    most: u64,
    /// The fewest tokens of a chat that is kept, and the fewest that a chat has
    /// of its own to get a file of its own.
    least: usize,
    files: Vec<Entry>,
    /// Whether the user knows that a chat did not fit.
    told: bool,
}

/// A sum of bytes. Each word changes one of four lanes in a way that can be
/// undone, so two rows of bytes that differ in one word have other sums.
struct Sum {
    lanes: [u64; 4],
    bytes: u64,
    /// The bytes after the last whole 32.
    rest: [u8; 32],
}

impl Sum {
    const ODD: u64 = 0x9e37_79b9_7f4a_7c15;

    fn new() -> Sum {
        Sum {
            lanes: [1, 2, 3, 4],
            bytes: 0,
            rest: [0; 32],
        }
    }

    fn mix(lane: u64, word: u64) -> u64 {
        (lane ^ word).wrapping_mul(Sum::ODD).rotate_left(29)
    }

    fn blocks(&mut self, blocks: &[[u8; 32]]) {
        let mut lanes = self.lanes;
        for b in blocks {
            for (lane, w) in lanes.iter_mut().zip(b.as_chunks::<8>().0) {
                *lane = Sum::mix(*lane, u64::from_le_bytes(*w));
            }
        }
        self.lanes = lanes;
    }

    /// Adds `bytes`. The sum does not depend on how the bytes are cut.
    fn add(&mut self, mut bytes: &[u8]) {
        let held = (self.bytes % 32) as usize;
        self.bytes += bytes.len() as u64;
        if held > 0 {
            let (first, others) = bytes.split_at(bytes.len().min(32 - held));
            self.rest[held..][..first.len()].copy_from_slice(first);
            if held + first.len() < 32 {
                return;
            }
            self.blocks(&[self.rest]);
            bytes = others;
        }
        let (all, rest) = bytes.as_chunks::<32>();
        self.blocks(all);
        self.rest[..rest.len()].copy_from_slice(rest);
    }

    fn end(mut self) -> u64 {
        let held = (self.bytes % 32) as usize;
        if held > 0 {
            self.rest[held..].fill(0);
            self.blocks(&[self.rest]);
        }
        let all = self.lanes.into_iter().fold(self.bytes, Sum::mix);
        Sum::mix(all, all >> 32)
    }
}

/// The sum of `parts`, for a key. Each thread sums a piece at a time.
pub(crate) fn sum_of(parts: &[&[u8]]) -> u64 {
    let pieces: Vec<&[u8]> = parts.iter().flat_map(|p| p.chunks(PIECE)).collect();
    let mut sums = vec![0u64; pieces.len()];
    crate::native::in_parallel(pieces.iter().zip(&mut sums), |(piece, to)| {
        let mut sum = Sum::new();
        sum.add(piece);
        *to = sum.end();
    });
    sums.into_iter().fold(0, Sum::mix)
}

fn damaged(what: &str) -> Error {
    Error::new(ErrorKind::InvalidData, format!("{what} changed"))
}

fn read_all<'a>(
    file: &File,
    mut at: u64,
    to: impl Iterator<Item = &'a mut [u8]>,
) -> std::io::Result<u64> {
    let mut sum = Sum::new();
    for piece in to {
        sys::read_exact_at(file, piece, at)?;
        sum.add(piece);
        at += piece.len() as u64;
    }
    Ok(sum.end())
}

/// Writes `from` at `at`, unless a request comes: then it says so and stops.
fn write_all<'a>(
    file: &File,
    at: &mut u64,
    from: impl Iterator<Item = &'a mut [u8]>,
    busy: &mut dyn FnMut() -> bool,
) -> std::io::Result<Option<u64>> {
    let mut sum = Sum::new();
    let mut since = 0;
    for piece in from {
        since += piece.len();
        if since >= PIECE {
            since = 0;
            if busy() {
                return Ok(None);
            }
        }
        sys::write_all_at(file, piece, *at)?;
        sum.add(piece);
        *at += piece.len() as u64;
    }
    Ok(Some(sum.end()))
}

impl Entry {
    /// A file `id` with nothing in it.
    fn new(id: u64, own: bool) -> Entry {
        Entry {
            id,
            own,
            parts: Vec::new(),
            end: 0,
            tokens: Vec::new(),
            top: 0,
            asked: 0,
            saves: Vec::new(),
            live: None,
            done: false,
            before: None,
            size: 0,
            old: None,
        }
    }

    /// What a model can go on with.
    fn whole(&self) -> Option<&Entry> {
        match self.done {
            true => Some(self),
            false => self.before.as_deref(),
        }
    }

    /// Says that another part comes, which ends the chat if `done`.
    fn goes_on_to(&mut self, done: bool) {
        self.before = match (done, self.done) {
            (true, _) => None,
            (false, true) => Some(Box::new(self.clone())),
            (false, false) => self.before.take(),
        };
        self.done = done;
    }

    /// Reads the heads of `file`, as far as they are whole. `None` if it does
    /// not start with a whole chat of the model `key`.
    fn read(file: &File, id: u64, key: u64) -> std::io::Result<Option<Entry>> {
        let size = file.metadata()?.len();
        let mut e = Entry::new(id, false);
        while e.add(file, size, key)? {}
        let whole = match e.done {
            true => Some(e),
            false => e.before.map(|e| *e),
        };
        Ok(whole.map(|e| Entry { size, ..e }))
    }

    /// Reads the head at the end of what was read. False if there is no whole
    /// one that follows the last.
    fn add(&mut self, file: &File, size: u64, key: u64) -> std::io::Result<bool> {
        let mut first = [0; WORDS * 8];
        let left = size.saturating_sub(self.end);
        if left < first.len() as u64 {
            return Ok(false);
        }
        sys::read_exact_at(file, &mut first, self.end)?;
        let before = self.parts.last().map_or(key, |p| p.head);
        let word = |b: &[u8], i: usize| u64::from_le_bytes(b[i * 8..][..8].try_into().unwrap());
        let [from, to, saves] = [2, 3, 6].map(|i| word(&first, i));
        // No more than `size`, so nothing overflows.
        if word(&first, 0) != MAGIC
            || word(&first, 1) != before
            || from > self.tokens.len() as u64
            || to < from
            || to - from > left / 4
            || saves > left / 32
        {
            return Ok(false);
        }
        let bytes = head_bytes((to - from) as usize, saves as usize);
        if bytes as u64 > left {
            return Ok(false);
        }
        let mut head = vec![0; bytes];
        sys::read_exact_at(file, &mut head, self.end)?;
        let (all, sum) = head.split_at(bytes - 8);
        let head_sum = word(sum, 0);
        let mut found = Sum::new();
        found.add(all);
        let end = word(all, 7);
        if found.end() != head_sum || end > size || end < self.end + bytes as u64 {
            return Ok(false);
        }
        self.goes_on_to(word(all, 11) != 0);
        self.tokens.truncate(from as usize);
        let tokens = &all[(WORDS + SAVE * saves as usize) * 8..];
        let tokens = tokens.as_chunks::<4>().0.iter();
        (self.tokens).extend(
            tokens
                .take((to - from) as usize)
                .map(|b| u32::from_le_bytes(*b)),
        );
        self.top = word(all, 4) as usize;
        self.asked = word(all, 5) as usize;
        let state = |i: usize, n: u64, ended: bool| State {
            n: n as usize,
            ended,
            at: word(all, i),
            sum: word(all, i + 1),
        };
        self.live = (word(all, 9) != 0).then(|| state(9, to, false));
        self.saves = (0..saves as usize)
            .map(|k| WORDS + SAVE * k)
            .map(|i| state(i + 2, word(all, i), word(all, i + 1) != 0))
            .collect();
        self.parts.push(Part {
            from: from as usize,
            to: to as usize,
            at: self.end + bytes as u64,
            sum: word(all, 8),
            head: head_sum,
        });
        self.end = end;
        Ok(true)
    }

    /// How many of the first tokens of `prompt` a model goes on after with
    /// this chat: 0 if none.
    fn goes_on(&self, prompt: &[u32], recurrent: bool, window: bool) -> usize {
        let n = self.shared(prompt);
        let live = self.live.is_some() || !(recurrent || window);
        let back = match recurrent {
            true => n == self.tokens.len(),
            false => !window || Kv::goes_back(self.top, n),
        };
        match live && back {
            true => n,
            false => {
                let before = self.saves.iter().map(|s| s.n).filter(|&s| s <= n);
                before.max().unwrap_or(0)
            }
        }
    }

    /// The tokens that `prompt` starts with too, with one of it left to read.
    fn shared(&self, prompt: &[u32]) -> usize {
        let same = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b);
        same.count().min(prompt.len().saturating_sub(1))
    }
}

/// The bytes of a head with `tokens` tokens and `saves` saves, which end with
/// its sum.
fn head_bytes(tokens: usize, saves: usize) -> usize {
    ((WORDS + SAVE * saves) * 8 + tokens * 4).next_multiple_of(8) + 8
}

impl Shelf {
    /// The chats of the model `key` in the folder `dir`, whose files may take
    /// `most` bytes. Only chats of at least `least` tokens are kept.
    pub fn open(dir: &Path, key: u64, most: u64, least: usize) -> Result<Shelf, String> {
        let mut shelf = Shelf {
            dir: dir.to_path_buf(),
            key,
            most,
            least,
            files: Vec::new(),
            told: false,
        };
        let opened = frugl_codegen_c::create_private_dir_all(dir).and_then(|_| {
            shelf.room(0, &[], None)?;
            for (path, _, used) in shelf.all()? {
                if let Some(id) = shelf.id(&path)
                    && let Ok(file) = File::open(&path)
                {
                    match Entry::read(&file, id, key)? {
                        Some(e) => shelf.files.push(e),
                        None if used.elapsed().is_ok_and(|t| t > HALF) => shelf.delete(id),
                        None => {}
                    }
                }
            }
            Ok(())
        });
        opened.map_err(|e| format!("{}: {}", dir.display(), io_message(&e)))?;
        Ok(shelf)
    }

    fn path(&self, id: u64) -> PathBuf {
        self.dir.join(format!("{:016x}-{id:016x}{EXT}", self.key))
    }

    /// The number in the name of a file of this model.
    fn id(&self, path: &Path) -> Option<u64> {
        let name = path.file_name()?.to_str()?.strip_suffix(EXT)?;
        let id = name.strip_prefix(&format!("{:016x}-", self.key))?;
        u64::from_str_radix(id, 16).ok()
    }

    /// The files of all models in the folder with their bytes, the one used
    /// longest ago first.
    fn all(&self) -> std::io::Result<Vec<(PathBuf, u64, SystemTime)>> {
        let mut all = Vec::new();
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            // One that another server deleted since is not there.
            if entry.file_name().to_string_lossy().ends_with(EXT)
                && let Ok(about) = entry.metadata()
                && let Ok(used) = about.modified()
            {
                all.push((entry.path(), about.len(), used));
            }
        }
        all.sort_by_key(|f| f.2);
        Ok(all)
    }

    /// Makes room for `more` bytes: deletes the files used longest ago, but not
    /// those of `stays` and none used since `used`. False if they do not fit.
    fn room(
        &mut self,
        more: u64,
        stays: &[u64],
        used: Option<SystemTime>,
    ) -> std::io::Result<bool> {
        let all = self.all()?;
        let mut held: u64 = all.iter().map(|f| f.1).sum();
        let free = sys::free_bytes(&self.dir).unwrap_or(u64::MAX);
        let most = (self.most).min(held.saturating_add(free.saturating_sub(SPARE)));
        let stays: Vec<PathBuf> = stays.iter().map(|&id| self.path(id)).collect();
        let goes = |path: &PathBuf, time: SystemTime| {
            !stays.contains(path) && used.is_none_or(|used| time < used)
        };
        let kept = all.iter().filter(|f| !goes(&f.0, f.2));
        if kept.map(|f| f.1).sum::<u64>() + more > most {
            return Ok(false);
        }
        // With the one that comes now.
        let mut files = all.len() + 1;
        for (path, bytes, time) in all {
            if held + more <= most && files <= FILES {
                break;
            }
            if goes(&path, time) && std::fs::remove_file(&path).is_ok() {
                held -= bytes;
                files -= 1;
                let id = self.id(&path);
                self.files.retain(|e| Some(e.id) != id);
            }
        }
        Ok(held + more <= most)
    }

    fn delete(&mut self, id: u64) {
        let _ = std::fs::remove_file(self.path(id));
        self.files.retain(|e| e.id != id);
    }

    /// The file that a model goes on with after the most tokens of `prompt`,
    /// and how many.
    pub fn find(&self, prompt: &[u32], recurrent: bool, window: bool) -> Option<(u64, usize)> {
        let of = |e: &Entry| (e.id, e.goes_on(prompt, recurrent, window));
        let whole = self.files.iter().filter_map(Entry::whole);
        whole.map(of).max_by_key(|f| f.1)
    }

    /// The most tokens that `prompt` and a chat on the disk start with.
    pub fn shared(&self, prompt: &[u32]) -> usize {
        let whole = self.files.iter().filter_map(Entry::whole);
        whole.map(|e| e.shared(prompt)).max().unwrap_or(0)
    }

    /// Whether no file holds the chat `tokens`, whose start `link` says is in
    /// one. A file that another chat went on with since is left to that one.
    pub fn lacks(&self, tokens: &[u32], link: Option<&Link>) -> bool {
        let last = |e: &Entry| e.parts.last().map_or(self.key, |p| p.head);
        (self.files.iter()).all(|e| {
            e.whole().is_none_or(|e| !e.tokens.starts_with(tokens))
                && link.is_none_or(|l| l.id != e.id || l.last == last(e))
        })
    }

    /// Reads what a model needs of the file `id` to go on with `prompt`. The
    /// states come into the free slots `slots`. A chat that comes back has all
    /// tokens of the file, and the cache holds those that `prompt` shares.
    /// `None` if the file is not what it was, which the user is told, and it is
    /// deleted. The cache then holds nothing.
    pub fn take(
        &mut self,
        id: u64,
        prompt: &[u32],
        held: Held,
        slots: impl Iterator<Item = usize>,
    ) -> Option<(Chat, Link)> {
        let e = self.files.iter().find(|e| e.id == id)?.whole()?;
        let path = self.path(id);
        match File::open(&path).and_then(|file| load(&file, e, e.shared(prompt), held, slots)) {
            Ok(got) => {
                sys::touch(&path);
                Some(got)
            }
            Err(error) => {
                // Another server may have taken it.
                if error.kind() != ErrorKind::NotFound {
                    let _ = crate::tell(&format!(
                        "note: {} is damaged ({}), so its chat is read again",
                        path.display(),
                        io_message(&error)
                    ));
                }
                self.delete(id);
                None
            }
        }
    }

    /// Keeps `chat`, whose start `link` says is in a file already. Stops when
    /// `busy` says that a request waits. What it wrote until then stays, and
    /// the next call goes on after it. A chat that was `used` last before others
    /// takes no room from those.
    pub fn put(
        &mut self,
        chat: &Chat,
        held: Held,
        link: &mut Option<Link>,
        used: Option<SystemTime>,
        busy: &mut dyn FnMut() -> bool,
    ) {
        if chat.tokens.len() < self.least {
            return;
        }
        if let Err(e) = self.try_put(chat, held, link, used, busy) {
            // A chat that it held before this one is still whole.
            if let Some(link) = link.take()
                && (self.files.iter()).any(|e| e.id == link.id && e.whole().is_none())
            {
                self.delete(link.id);
            }
            // The rest of the run does without.
            self.most = 0;
            let _ = crate::tell(&format!(
                "note: {} cannot hold the chats ({}), so this server keeps no more of them",
                self.dir.display(),
                io_message(&e)
            ));
        }
    }

    fn try_put(
        &mut self,
        chat: &Chat,
        mut held: Held,
        link: &mut Option<Link>,
        used: Option<SystemTime>,
        busy: &mut dyn FnMut() -> bool,
    ) -> std::io::Result<()> {
        let n = chat.tokens.len();
        if self.most == 0 {
            return Ok(());
        }
        let (each, state) = (held.each(), held.state as u64);
        *link = link.take().and_then(|l| self.goes_on_in(l));
        if let Some(l) = link
            && let Some(e) = self.files.iter().find(|e| e.id == l.id)
            && l.n == n
            && e.tokens.len() == n
            && (state == 0 || e.live.is_some())
            && e.parts.last().is_some_and(|p| p.head == l.last)
        {
            return Ok(());
        }
        let step = (PART / each.max(1)).max(1);
        let bytes = |from: usize, states: usize| {
            let parts = (n - from) / step + 2;
            let heads = parts * head_bytes(1, chat.saves.len()) + (n - from) * 4;
            ((n - from) * each + heads) as u64 + states as u64 * state
        };
        let known = |l: &Link, at: usize| l.saves.iter().any(|s| s.n == at);
        let new = |l: &Link| 1 + chat.saves.iter().filter(|s| !known(l, s.1)).count();
        let whole = bytes(0, 1 + chat.saves.len());
        // Half of a file may hold what later parts replaced. Then the chat gets
        // a new one, and the old one stays until that is whole.
        let mut old = None;
        if let Some(l) = link
            && let Some(e) = self.files.iter().find(|e| e.id == l.id)
        {
            old = e.old;
            if e.end + bytes(l.n, new(l)) > 2 * whole {
                old = Some(l.id);
                *link = None;
            }
        }
        let more = link.as_ref().map_or(whole, |l| bytes(l.n, new(l)));
        let stays: Vec<u64> = link.iter().map(|l| l.id).chain(old).collect();
        if !self.room(more, &stays, used)? {
            // The folder is too small for both, or for what the file has too much.
            let id = link.as_ref().map(|l| l.id).filter(|_| whole <= self.most);
            let done = |e: &&Entry| Some(e.id) == id && e.whole().is_some();
            if let Some(old) = old.or(self.files.iter().find(done).map(|e| e.id)) {
                self.delete(old);
                *link = link.take().filter(|l| l.id != old);
                return self.try_put(chat, held, link, used, busy);
            }
            if used.is_none() && !std::mem::replace(&mut self.told, true) {
                let _ = crate::tell(&format!(
                    "note: a chat of {n} tokens takes {} on the disk, which is more than \
                     {} may hold, so it is not kept. --disk SIZE sets how much it may",
                    frugl_plan::fmt_bytes(whole),
                    self.dir.display()
                ));
            }
            return Ok(());
        }
        let Some(file) = self.own(link)? else {
            // Its file is gone, so it gets another one.
            return self.try_put(chat, held, link, used, busy);
        };
        let id = link.as_ref().expect("it has a file now").id;
        loop {
            let l = link.as_mut().expect("it has a file now");
            let e = self.files.iter_mut().find(|e| e.id == id);
            let e = e.expect("room keeps it");
            e.old = old;
            let to = n.min((l.n / step + 1) * step);
            let whole = e.write(&file, chat, &mut held, l, to, self.key, busy);
            if !matches!(whole, Ok(true)) {
                // What it wrote after the last whole part.
                file.set_len(e.end)?;
                return whole.map(|_| ());
            }
            if to == n {
                e.old = None;
                if let Some(old) = old {
                    self.delete(old);
                }
                return used.map_or(Ok(()), |used| file.set_modified(used));
            }
        }
    }

    /// `link` as far as its file still holds it. `None` if the chat needs
    /// another file: its own is gone, or holds another chat after the start
    /// that they share.
    fn goes_on_in(&self, mut link: Link) -> Option<Link> {
        let e = self.files.iter().find(|e| e.id == link.id)?;
        let at = e.parts.iter().position(|p| p.head == link.last);
        let after = match at {
            Some(at) => &e.parts[at + 1..],
            None if link.last == self.key => &e.parts[..],
            None => return None,
        };
        link.n = after.iter().map(|p| p.from).fold(link.n, usize::min);
        (e.tokens.len() - link.n < self.least).then_some(link)
    }

    /// Opens the file of `link` for writing, under a name that only this
    /// process writes to, or a new one. `None` if another server took it or
    /// went on with it, and then there is no link.
    fn own(&mut self, link: &mut Option<Link>) -> std::io::Result<Option<File>> {
        let time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
        let time = time.map_or(0, |t| t.as_nanos() as u64);
        let new = Sum::mix(time, u64::from(std::process::id()));
        let path = self.path(new);
        let mut options = OpenOptions::new();
        options.write(true);
        let new_file = link.is_none();
        let id = match link {
            Some(l) => {
                let old = self.path(l.id);
                let e = self.files.iter_mut().find(|e| e.id == l.id);
                let e = e.expect("the link was checked");
                if !e.own {
                    let same = std::fs::metadata(&old).is_ok_and(|m| m.len() == e.size);
                    if !same || std::fs::rename(old, path).is_err() {
                        self.files.retain(|e| e.id != l.id);
                        *link = None;
                        return Ok(None);
                    }
                    (e.id, e.own, l.id) = (new, true, new);
                }
                l.id
            }
            None => {
                options.create_new(true);
                #[cfg(unix)]
                std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
                self.files.push(Entry::new(new, true));
                *link = Some(Link {
                    id: new,
                    last: self.key,
                    n: 0,
                    saves: Vec::new(),
                });
                new
            }
        };
        match options.open(self.path(id)) {
            Ok(file) => {
                // Someone cut it off.
                let end = self.files.iter().find(|e| e.id == id).map(|e| e.end);
                if end > Some(file.metadata()?.len()) {
                    self.delete(id);
                    *link = None;
                    return Ok(None);
                }
                Ok(Some(file))
            }
            // Another server took it or deleted it to make room.
            Err(e) if e.kind() == ErrorKind::NotFound && !new_file => {
                self.files.retain(|e| e.id != id);
                *link = None;
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
}

impl Entry {
    /// Adds a part with the positions of `chat` from `link.n` to `to`, and with
    /// the states if those are all. False if a request came before it was whole.
    #[allow(clippy::too_many_arguments)]
    fn write(
        &mut self,
        file: &File,
        chat: &Chat,
        held: &mut Held,
        link: &mut Link,
        to: usize,
        key: u64,
        busy: &mut dyn FnMut() -> bool,
    ) -> std::io::Result<bool> {
        let (from, last) = (link.n, to == chat.tokens.len());
        let known = |n: usize| link.saves.iter().find(|s| s.n == n).copied();
        // Without the last part, the states that the file has.
        let kept = |s: &&(usize, usize, bool)| last || known(s.1).is_some() && s.1 <= from;
        let saves: Vec<_> = chat.saves.iter().filter(kept).collect();
        let bytes = head_bytes(to - from, saves.len());
        let start = self.end + bytes as u64;
        let mut at = start;
        let Some(sum) = write_all(file, &mut at, held.positions(from, to), busy)? else {
            return Ok(false);
        };
        let mut states = Vec::new();
        for &&(slot, n, ended) in &saves {
            let state = match known(n) {
                Some(state) => State { ended, ..state },
                None => {
                    let start = at;
                    let copy = held.saved[slot].iter_mut();
                    let pieces = copy.flat_map(|b| b.chunks_mut(PIECE));
                    let Some(sum) = write_all(file, &mut at, pieces, busy)? else {
                        return Ok(false);
                    };
                    let at = start;
                    State { n, ended, at, sum }
                }
            };
            states.push(state);
        }
        // Nothing was read since a state that was saved after all tokens.
        let mut live = states.iter().find(|s| last && s.n == to).copied();
        if last && live.is_none() && !held.running.is_empty() {
            let start = at;
            let pieces = held.running.iter_mut().flat_map(|b| b.chunks_mut(PIECE));
            let Some(sum) = write_all(file, &mut at, pieces, busy)? else {
                return Ok(false);
            };
            let (n, at) = (to, start);
            let ended = false;
            live = Some(State { n, ended, at, sum });
        }
        let before = self.parts.last().map_or(key, |p| p.head);
        let mut words = vec![MAGIC, before];
        words.extend([from, to, chat.top, chat.asked, saves.len()].map(|n| n as u64));
        words.extend([at, sum]);
        words.extend(live.map_or([0, 0], |s| [s.at, s.sum]));
        words.push(u64::from(last));
        for s in &states {
            words.extend([s.n as u64, u64::from(s.ended), s.at, s.sum]);
        }
        let mut head: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        head.extend(chat.tokens[from..to].iter().flat_map(|k| k.to_le_bytes()));
        head.resize(bytes - 8, 0);
        let mut head_sum = Sum::new();
        head_sum.add(&head);
        let head_sum = head_sum.end();
        head.extend(head_sum.to_le_bytes());
        // The last part of a file ends where the file does.
        file.set_len(at)?;
        sys::write_all_at(file, &head, self.end)?;
        self.goes_on_to(last);
        self.parts.push(Part {
            from,
            to,
            at: start,
            sum,
            head: head_sum,
        });
        self.end = at;
        self.tokens.truncate(from);
        self.tokens.extend(&chat.tokens[from..to]);
        (self.top, self.asked) = (chat.top, chat.asked);
        (self.saves, self.live) = (states.clone(), live);
        (link.last, link.n) = (head_sum, to);
        if last {
            link.saves = states;
        }
        Ok(true)
    }
}

/// Reads from `file`, that of `e`, what a model needs to go on after its first
/// `n` tokens.
fn load(
    file: &File,
    e: &Entry,
    n: usize,
    mut held: Held,
    slots: impl Iterator<Item = usize>,
) -> std::io::Result<(Chat, Link)> {
    let mut end = usize::MAX;
    let mut needed = Vec::new();
    for p in e.parts.iter().rev() {
        if p.from < p.to.min(end).min(n) {
            needed.push(p);
        }
        end = end.min(p.from);
    }
    // In order, as a later part takes the place of what one before it has.
    for p in needed.iter().rev() {
        if read_all(file, p.at, held.positions(p.from, p.to))? != p.sum {
            return Err(damaged("its cache"));
        }
    }
    if let Some(s) = e.live {
        let pieces = held.running.iter_mut().flat_map(|b| b.chunks_mut(PIECE));
        if read_all(file, s.at, pieces)? != s.sum {
            return Err(damaged("its state"));
        }
    }
    let mut saves = Vec::new();
    for (s, slot) in e.saves.iter().filter(|s| s.n <= n).zip(slots) {
        let mut copy: Vec<Vec<u8>> = held.running.iter().map(|r| vec![0; r.len()]).collect();
        let pieces = copy.iter_mut().flat_map(|b| b.chunks_mut(PIECE));
        if read_all(file, s.at, pieces)? != s.sum {
            return Err(damaged("a saved state"));
        }
        if held.saved.len() <= slot {
            held.saved.resize_with(slot + 1, Vec::new);
        }
        held.saved[slot] = copy;
        saves.push((slot, s.n, s.ended));
    }
    let chat = Chat {
        tokens: e.tokens.clone(),
        top: e.top,
        asked: e.asked,
        saves,
    };
    let link = Link {
        id: e.id,
        last: e.parts.last().expect("a file has a part").head,
        n: e.tokens.len(),
        saves: e.saves.clone(),
    };
    Ok((chat, link))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, Device, Draw, Feed, Placed, Predict, Rng};
    use std::cell::Cell;

    const T: usize = 400;

    /// A model whose cache holds each token twice and whose logits depend on
    /// all of them, and on a running sum of them if it is recurrent. A step
    /// writes other bits than a prefill, as with a matrix library, and `bits`
    /// tells them apart.
    struct Fake {
        cache: Vec<u8>,
        state: Vec<u8>,
        recurrent: bool,
        saved: Vec<Vec<Vec<u8>>>,
        parked: Vec<Vec<Vec<u8>>>,
        read: usize,
    }

    impl Fake {
        fn new(recurrent: bool) -> Fake {
            Fake {
                cache: vec![0; 2 * T * 4],
                state: vec![0; if recurrent { 100 } else { 0 }],
                recurrent,
                saved: Vec::new(),
                parked: Vec::new(),
                read: 0,
            }
        }
    }

    impl Predict for Fake {
        fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
            let (tokens, from) = match &feed {
                Feed::Next(k, pos) => (std::slice::from_ref(k), *pos),
                Feed::Window(w, from) => (&w[*from..], *from),
            };
            let step = matches!(feed, Feed::Next(..)) as u8;
            self.read += tokens.len();
            for (i, k) in tokens.iter().enumerate() {
                for block in 0..2 {
                    let at = (block * T + from + i) * 4;
                    self.cache[at..][..4].copy_from_slice(&[*k as u8, block as u8, 7, step]);
                }
            }
            if self.recurrent {
                if from == 0 {
                    self.state.fill(0);
                }
                for &k in tokens {
                    for (i, s) in self.state.iter_mut().enumerate() {
                        *s = s.wrapping_mul(31).wrapping_add(k as u8 + i as u8);
                    }
                }
            }
            let n = (from + tokens.len()) * 4;
            let blocks = [&self.cache[..n], &self.cache[T * 4..][..n], &self.state];
            let mut sum = Sum::new();
            blocks.iter().for_each(|b| sum.add(b));
            let bits = sum.end();
            // The next token does not depend on how the tokens were read.
            let next = (blocks[0].chunks(4)).fold(3, |h: usize, b| (h * 31 + b[0] as usize) % 997);
            let mut row = vec![0.0; 50];
            row[next % 50] = 1.0 + (bits >> 12) as f64 / (1u64 << 52) as f64;
            Ok(row)
        }

        fn show(&mut self, _: &[Placed]) -> Result<(), String> {
            Ok(())
        }

        fn save(&mut self, slot: usize) -> Result<bool, String> {
            if self.recurrent {
                self.saved
                    .resize(self.saved.len().max(slot + 1), Vec::new());
                self.saved[slot] = vec![self.state.clone()];
            }
            Ok(self.recurrent)
        }

        fn restore(&mut self, slot: usize) -> Result<(), String> {
            self.state.copy_from_slice(&self.saved[slot][0]);
            Ok(())
        }

        fn keep_saves(&mut self, slots: &[usize]) {
            crate::sample::free_others(&mut self.saved, slots);
        }

        fn parks(&self, n: usize, _: usize) -> usize {
            8 * n
        }

        fn park(&mut self, slot: usize, _: usize, n: usize, _: usize) -> Result<(), String> {
            self.parked
                .resize(self.parked.len().max(slot + 1), Vec::new());
            let blocks = self.cache.chunks(T * 4);
            self.parked[slot] = blocks.map(|b| b[..n * 4].to_vec()).collect();
            Ok(())
        }

        fn fetch(&mut self, slot: usize, n: usize) -> Result<(), String> {
            for (to, from) in self.cache.chunks_mut(T * 4).zip(&self.parked[slot]) {
                to[..n * 4].copy_from_slice(&from[..n * 4]);
            }
            Ok(())
        }

        fn copy(&mut self, slot: usize) -> Option<Held<'_>> {
            let blocks = self.parked[slot].iter_mut();
            Some(Held {
                blocks: blocks.map(|b| (4, &mut b[..])).collect(),
                running: Vec::new(),
                state: self.state.len(),
                saved: &mut self.saved,
            })
        }

        fn held(&mut self) -> Option<Held<'_>> {
            let state = self.state.len();
            let running = match self.recurrent {
                true => vec![&mut self.state[..]],
                false => Vec::new(),
            };
            Some(Held {
                blocks: self.cache.chunks_mut(T * 4).map(|b| (4, b)).collect(),
                running,
                state,
                saved: &mut self.saved,
            })
        }
    }

    /// A folder that goes when the test is done with it.
    struct Folder(PathBuf);

    impl std::ops::Deref for Folder {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn folder() -> Folder {
        Folder(frugl_codegen_c::new_temp_dir("shelf").unwrap())
    }

    fn server(dir: &Path, key: u64, most: u64, recurrent: bool) -> (Context, Fake) {
        let ctx = Context::new(T, 16, 50, Device::Cpu);
        let mut ctx = if recurrent { ctx.recurrent() } else { ctx };
        ctx.keep_on(Shelf::open(dir, key, most, 30).unwrap());
        (ctx, Fake::new(recurrent))
    }

    type Got = (usize, Vec<u32>, Vec<u64>);

    /// The tokens that the cache held, the reply and the bits of its logits.
    fn ask((ctx, m): &mut (Context, Fake), prompt: &[u32]) -> Got {
        let held = ctx.turn(m, prompt, 0, Vec::new()).unwrap();
        ctx.reply_at(prompt.len() - 1);
        let draw = Draw {
            logits: true,
            ..Draw::new(0.0, 6)
        };
        let mut bits = Vec::new();
        ctx.generate(m, true, &draw, &[], &mut Rng(0), &mut |_, row| {
            bits.extend(row.unwrap().iter().map(|v| v.to_bits()));
            true
        })
        .unwrap();
        (held, ctx.tokens()[prompt.len()..].to_vec(), bits)
    }

    fn keep((ctx, m): &mut (Context, Fake)) {
        ctx.keep(m, &mut || false);
    }

    fn files(dir: &Path) -> Vec<PathBuf> {
        let all = std::fs::read_dir(dir).unwrap();
        let mut all: Vec<PathBuf> = all.map(|e| e.unwrap().path()).collect();
        all.sort();
        all
    }

    fn text(n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| (rng.next_u64() % 50) as u32).collect()
    }

    /// A chat that goes on, goes back and starts again, on a server that never
    /// stops and on one that starts again before each turn: both hold the same
    /// tokens and give the same bits.
    #[test]
    fn a_restart_changes_no_bit() {
        for recurrent in [false, true] {
            for seed in 0..30 {
                let dir = folder();
                let mut below = {
                    let mut rng = Rng(seed);
                    move |n: usize| (rng.next_u64() % n as u64) as usize
                };
                let other = folder();
                let mut stays = server(&other, 1, u64::MAX, recurrent);
                let mut talk = text(100 + below(100), seed);
                for turn in 0..12 {
                    let mut again = server(&dir, 1, u64::MAX, recurrent);
                    let got = ask(&mut again, &talk);
                    assert_eq!(got, ask(&mut stays, &talk), "turn {turn} of {seed}");
                    assert!(turn == 0 || recurrent || got.0 >= 80);
                    keep(&mut again);
                    talk.extend(&got.1);
                    match below(4) {
                        0 => talk.truncate(talk.len() - below(12)),
                        1 if below(3) == 0 => talk.truncate(80 + below(talk.len() - 80)),
                        _ => {}
                    }
                    talk.truncate(T - 60);
                    talk.extend(text(1 + below(40), 1000 * seed + turn));
                }
                assert!(files(&dir).len() <= 12);
            }
        }
    }

    /// Two servers with one folder, several chats, saves that a request
    /// stops, restarts, a small folder and damage at random: each reply is
    /// that of a model that read only its prompt, and the folder keeps to its
    /// limit.
    #[test]
    fn nothing_that_happens_to_the_files_changes_a_reply() {
        let (mut back, mut stopped) = (0, 0);
        for seed in 0..60 {
            let recurrent = seed % 2 == 1;
            let mut rng = Rng(seed);
            let mut below = move |n: usize| (rng.next_u64() % n as u64) as usize;
            let dir = folder();
            let most = [2_000, 6_000, 1 << 30][below(3)];
            let room = [0, 5_000][below(2)];
            let new = || {
                let (ctx, m) = server(&dir, 1, most, recurrent);
                (ctx.with_room(room), m)
            };
            let mut servers = [new(), new()];
            let mut talks: Vec<Vec<u32>> = (0..3).map(|k| text(35 + below(150), k)).collect();
            // Two of them share their start.
            talks[1] = [&talks[0][..30], &talks[1]].concat();
            for turn in 0..40 {
                let (s, k) = (below(2), below(3));
                if below(3) == 0 {
                    servers[s] = new();
                }
                let server = &mut servers[s];
                server.1.read = 0;
                let got = ask(server, &talks[k]);
                back += usize::from(got.0 > 30);
                let mut alone = Context::new(T, 16, 50, Device::Cpu);
                let mut m = Fake::new(recurrent);
                if recurrent {
                    alone = alone.recurrent();
                }
                let want = ask(&mut (alone, m_of(&mut m)), &talks[k]);
                assert_eq!(got.1, want.1, "turn {turn} of {seed}");
                let left = Cell::new(match below(3) {
                    0 => below(30),
                    _ => usize::MAX,
                });
                server.0.keep(&mut server.1, &mut || {
                    left.set(left.get().saturating_sub(1));
                    left.get() == 0
                });
                stopped += usize::from(left.get() == 0);
                let all = files(&dir);
                let held = all.iter().map(|f| f.metadata().unwrap().len());
                assert!(held.sum::<u64>() <= most, "turn {turn} of {seed}");
                talks[k].extend(&got.1);
                if below(4) == 0 {
                    let n = 30 + below(talks[k].len() - 30);
                    talks[k].truncate(n);
                }
                talks[k].truncate(T - 60);
                talks[k].extend(text(1 + below(40), 1000 * seed + turn));
                let all = files(&dir);
                if below(6) == 0 && !all.is_empty() {
                    let path = &all[below(all.len())];
                    let mut bytes = std::fs::read(path).unwrap();
                    if !bytes.is_empty() {
                        let at = below(bytes.len());
                        match below(2) {
                            0 => bytes.truncate(at),
                            _ => bytes[at] ^= 1 << below(8),
                        }
                        std::fs::write(path, bytes).unwrap();
                    }
                }
            }
        }
        assert!(back > 500 && stopped > 100, "{back} {stopped}");
    }

    /// A chat that a short request pushes out before it is written, as the side
    /// requests of an agent do, is written from its copy. If the folder has no
    /// room for both, the one used last stays.
    #[test]
    fn a_chat_that_another_pushed_out_is_kept_too() {
        for recurrent in [false, true] {
            for most in [u64::MAX, 2_800] {
                let (dir, other) = (folder(), folder());
                let new = |dir: &Path| {
                    let (ctx, m) = server(dir, 1, most, recurrent);
                    (ctx.with_room(10_000), m)
                };
                let mut stays = new(&other);
                let mut again = new(&dir);
                let (mut talk, side) = (text(120, 1), text(110, 2));
                let got = ask(&mut again, &talk);
                assert_eq!(got, ask(&mut stays, &talk));
                assert_eq!(ask(&mut again, &side), ask(&mut stays, &side));
                for _ in 0..3 {
                    keep(&mut again);
                    assert_eq!(files(&dir).len(), if most == 2_800 { 1 } else { 2 });
                }
                talk.extend(&got.1);
                talk.extend(text(5, 3));
                let got = ask(&mut new(&dir), &talk);
                match most {
                    2_800 => assert_eq!(got.0, 0),
                    _ => assert_eq!(got, ask(&mut stays, &talk)),
                }
                assert_eq!(got.0 >= 120, most > 2_800);
            }
        }
    }

    /// A save that takes the place of a file with much that is old in it leaves
    /// that file until it is whole, so a server that stops then has the chat.
    #[test]
    fn a_new_file_is_whole_before_the_old_one_goes() {
        for recurrent in [false, true] {
            for most in [u64::MAX, 6_000] {
                let dir = folder();
                let mut stays = server(&dir, 1, most, recurrent);
                let (mut talk, mut two) = (text(150, 1), 0);
                for turn in 0..30 {
                    let got = ask(&mut stays, &talk);
                    let read = stays.0.cached();
                    // It stops at each part, and in between the server ends.
                    for save in 0.. {
                        assert!(save < 50, "it never ends");
                        let mut pieces = 9 + 3 * save;
                        stays.0.keep(&mut stays.1, &mut || {
                            pieces -= 1;
                            pieces == 0
                        });
                        two += usize::from(files(&dir).len() == 2);
                        let all = files(&dir);
                        let bytes = all.iter().map(|f| f.metadata().unwrap().len());
                        assert!(bytes.sum::<u64>() <= most);
                        let next = [&stays.0.tokens()[..read], &[1, 2]].concat();
                        let held = ask(&mut server(&dir, 1, most, recurrent), &next).0;
                        // A running state after what changed is of no use.
                        let old = turn > 0 && most == u64::MAX && !recurrent;
                        assert!(!old || held >= 150, "{held}");
                        if pieces > 0 {
                            assert_eq!(held, read);
                            break;
                        }
                    }
                    // The last reply and a little more change each time.
                    talk.truncate(150 + turn);
                    talk.extend(&got.1[..3]);
                    talk.extend(text(20, 100 + turn as u64));
                }
                if !recurrent && most == u64::MAX {
                    assert!(two > 0 && files(&dir).len() == 1, "{two}");
                }
            }
        }
    }

    /// Two servers in one folder: one that takes the file of the other after
    /// that wrote more leaves it alone, and one whose file was taken writes
    /// another.
    #[test]
    fn two_servers_keep_the_turns_of_both() {
        for recurrent in [false, true] {
            let dir = folder();
            let new = || server(&dir, 1, u64::MAX, recurrent);
            let turn = |server: &mut (Context, Fake), talk: &mut Vec<u32>, seed: u64| {
                talk.extend(ask(server, talk).1);
                keep(server);
                talk.extend(text(20, seed));
            };
            let (mut a, mut talk) = (new(), text(100, 1));
            turn(&mut a, &mut talk, 2);
            let (mut b, mut other) = (new(), talk.clone());
            turn(&mut a, &mut talk, 3);
            turn(&mut b, &mut other, 4);
            assert!(ask(&mut new(), &talk).0 >= talk.len() - 21);
            assert!(ask(&mut new(), &other).0 >= other.len() - 21);
            // The next one takes the file that `a` still writes to.
            turn(&mut new(), &mut talk.clone(), 5);
            turn(&mut a, &mut talk, 6);
            turn(&mut a, &mut talk, 7);
            assert!(ask(&mut new(), &talk).0 >= talk.len() - 21);
        }
    }

    fn m_of(m: &mut Fake) -> Fake {
        std::mem::replace(m, Fake::new(false))
    }

    /// A file that is cut off anywhere, or has any byte changed, gives the bits
    /// of a model without a file, and so does that of another model.
    #[test]
    fn a_damaged_file_is_read_again() {
        for recurrent in [false, true] {
            let dir = folder();
            let mut first = server(&dir, 1, u64::MAX, recurrent);
            let mut talk = text(70, 5);
            talk.extend(ask(&mut first, &talk).1);
            keep(&mut first);
            talk.extend(text(3, 6));
            let path = files(&dir).pop().unwrap();
            let whole = std::fs::read(&path).unwrap();
            let want = ask(&mut server(&folder(), 1, u64::MAX, recurrent), &talk);
            let run = |bytes: &[u8], key: u64| {
                std::fs::write(&path, bytes).unwrap();
                ask(&mut server(&dir, key, u64::MAX, recurrent), &talk)
            };
            let kept = run(&whole, 1);
            assert_eq!((kept.0, &kept.1), (75, &want.1));
            assert_eq!(run(&whole, 2), want);
            for at in 0..whole.len() {
                let mut bytes = whole.clone();
                bytes[at] ^= 0x10;
                let got = run(&bytes, 1);
                assert_eq!(got, want, "byte {at}");
                assert_eq!(run(&whole[..at], 1), want, "cut at {at}");
            }
        }
    }

    /// The file used longest ago goes first, a chat that fits nowhere is not
    /// kept and only the user can read the files.
    #[test]
    fn the_folder_keeps_the_chats_used_last() {
        let dir = folder();
        let most = 4_000;
        let mut server = server(&dir, 1, most, false);
        let used = |back: u64, path: &Path| {
            let file = File::options().write(true).open(path).unwrap();
            let time = SystemTime::now() - std::time::Duration::from_secs(back);
            file.set_modified(time).unwrap();
        };
        let mut names = Vec::new();
        for k in 0..3 {
            ask(&mut server, &text(70, k));
            keep(&mut server);
            let new = files(&dir).into_iter().find(|f| !names.contains(f));
            names.push(new.unwrap());
            used(100 - k, &names[k as usize]);
        }
        // The first comes back, so the second is the oldest.
        assert!(ask(&mut server, &text(75, 0)).0 >= 70);
        ask(&mut server, &text(70, 9));
        keep(&mut server);
        let left = files(&dir);
        assert!(left.contains(&names[0]) && !left.contains(&names[1]));
        assert!(!left.contains(&names[2]) || left.len() == 3);
        ask(&mut server, &text(390, 8));
        keep(&mut server);
        assert_eq!(files(&dir), left);
        #[cfg(unix)]
        for f in left {
            let mode =
                std::os::unix::fs::PermissionsExt::mode(&f.metadata().unwrap().permissions());
            assert_eq!(mode & 0o777, 0o600);
        }
    }
}
