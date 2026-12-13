//! Training data, read as characters or as llm.c token files, and batches.

use crate::chat::{Chats, Conversation, Prompt, Template, read_chats, read_prompts};
use crate::tokenizer::Tokenizer;
use std::io::{Read, Write};
use std::path::Path;

/// The character vocabulary of a set of texts: their distinct characters
/// in sorted order. Token `i` is `chars[i]`.
#[derive(Clone, PartialEq, Debug)]
pub struct Vocab {
    pub chars: Vec<char>,
}

impl Vocab {
    pub fn new<'a>(texts: impl IntoIterator<Item = &'a str>) -> Vocab {
        let mut chars: Vec<char> = texts.into_iter().flat_map(str::chars).collect();
        chars.sort_unstable();
        chars.dedup();
        Vocab { chars }
    }

    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// The tokens of `text`, or the first character not in the vocabulary.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, char> {
        text.chars()
            .map(|c| {
                self.chars
                    .binary_search(&c)
                    .map(|i| i as u32)
                    .map_err(|_| c)
            })
            .collect()
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        tokens.iter().map(|&t| self.chars[t as usize]).collect()
    }
}

/// The contents of a data file.
#[derive(Clone, PartialEq, Debug)]
pub enum Data {
    /// Text, read as one token per character.
    Text(String),
    /// Token ids, used as they are.
    Tokens(Tokens),
    /// Conversations, which a tokenizer and its chat template turn into
    /// tokens.
    Chats(Vec<Conversation>),
    /// Prompts that GRPO draws replies to, from a `.jsonl` file of a
    /// program with a `reward` clause.
    Prompts(Vec<Prompt>),
}

/// The data of a source that a trainer draws batches from.
#[derive(Clone, PartialEq, Debug)]
pub enum Source {
    /// The tokens of text or of a token file. A batch row is a window of
    /// them at a random position.
    Tokens(Tokens),
    /// Conversations. A batch row is one conversation.
    Chats(Chats),
    /// Prompts that GRPO draws replies to.
    Prompts(Prompts),
}

impl Source {
    /// The tokens of a source of text or token files.
    pub fn tokens(&self) -> Option<&Tokens> {
        match self {
            Source::Tokens(t) => Some(t),
            Source::Chats(_) | Source::Prompts(_) => None,
        }
    }
}

/// The prompts of a `.jsonl` file, and once a chat template has made
/// them into tokens, the tokens of each up to the start of the reply.
#[derive(Clone, PartialEq, Debug)]
pub struct Prompts {
    /// The file, for messages.
    pub file: String,
    /// The prompts, in the order of the file.
    pub prompts: Vec<Prompt>,
    pub(crate) tokens: Vec<Vec<u32>>,
}

impl Prompts {
    pub(crate) fn new(file: String, prompts: Vec<Prompt>) -> Prompts {
        Prompts {
            file,
            prompts,
            tokens: Vec::new(),
        }
    }

    /// Whether the prompts were made into tokens.
    pub fn ready(&self) -> bool {
        self.tokens.len() == self.prompts.len()
    }

    /// Makes each prompt into the tokens that `template` writes for it, up
    /// to the start of the reply. A prompt must leave room for a reply in
    /// the `t` tokens the model sees.
    pub(crate) fn tokenize(
        &mut self,
        tk: &Tokenizer,
        template: &Template,
        t: usize,
    ) -> Result<(), String> {
        let mut tokens = Vec::with_capacity(self.prompts.len());
        for p in &self.prompts {
            let (ids, _) = template.tokens(tk, &p.messages, &[], true)?;
            if ids.len() >= t {
                return Err(format!(
                    "{}:{}: the prompt has {} tokens, which leave no room for a reply in T = {t}",
                    self.file,
                    p.line,
                    ids.len()
                ));
            }
            tokens.push(ids);
        }
        self.tokens = tokens;
        Ok(())
    }
}

/// Token ids, in memory or mapped from a token file. Mapping a large
/// token file lets the system page it in as batches read it, and drop it
/// again, instead of holding all of it in memory. Each id takes 16 bits,
/// or 32 bits for a vocabulary of more than 65,536 tokens.
pub struct Tokens(Store);

enum Store {
    Short(Vec<u16>),
    Long(Vec<u32>),
    #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
    Mapped(map::Map),
}

/// The ids of `Tokens` as they are stored.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Ids<'a> {
    Short(&'a [u16]),
    Long(&'a [u32]),
}

impl Ids<'_> {
    pub fn len(&self) -> usize {
        match self {
            Ids::Short(s) => s.len(),
            Ids::Long(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, i: usize) -> u32 {
        match self {
            Ids::Short(s) => s[i] as u32,
            Ids::Long(s) => s[i],
        }
    }
}

impl Tokens {
    pub fn ids(&self) -> Ids<'_> {
        match &self.0 {
            Store::Short(v) => Ids::Short(v),
            Store::Long(v) => Ids::Long(v),
            #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
            Store::Mapped(m) => m.tokens(),
        }
    }

    pub fn len(&self) -> usize {
        self.ids().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The id at position `i`.
    pub fn get(&self, i: usize) -> u32 {
        self.ids().get(i)
    }

    /// The position of the first token that is `limit` or more. A mapped
    /// token file is scanned with reads instead of through the mapping,
    /// so its pages stay in the system's file cache and take none of this
    /// process's memory.
    pub(crate) fn first_at_least(&self, limit: usize) -> Result<Option<usize>, String> {
        let at_least = |k: u32| k as usize >= limit;
        match &self.0 {
            Store::Short(v) => Ok(v.iter().position(|&k| at_least(k as u32))),
            Store::Long(v) => Ok(v.iter().position(|&k| at_least(k))),
            #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
            Store::Mapped(m) => m.first_at_least(limit).map_err(|e| crate::io_message(&e)),
        }
    }
}

impl From<Vec<u16>> for Tokens {
    fn from(v: Vec<u16>) -> Tokens {
        Tokens(Store::Short(v))
    }
}

impl From<Vec<u32>> for Tokens {
    fn from(v: Vec<u32>) -> Tokens {
        Tokens(Store::Long(v))
    }
}

impl Clone for Tokens {
    fn clone(&self) -> Tokens {
        match self.ids() {
            Ids::Short(s) => s.to_vec().into(),
            Ids::Long(s) => s.to_vec().into(),
        }
    }
}

/// Tokens are equal when their ids are, whatever their width.
impl PartialEq for Tokens {
    fn eq(&self, other: &Tokens) -> bool {
        let (a, b) = (self.ids(), other.ids());
        a.len() == b.len() && (0..a.len()).all(|i| a.get(i) == b.get(i))
    }
}

impl std::fmt::Debug for Tokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.ids() {
            Ids::Short(s) => s.fmt(f),
            Ids::Long(s) => s.fmt(f),
        }
    }
}

/// Reads a data file named in a `train` block: a `.txt` file as text, a
/// `.bin` file of tokens as llm.c writes them or a `.jsonl` file of
/// conversations, or with `prompts`, of the prompts of GRPO.
pub fn read_data(path: &Path, prompts: bool) -> Result<Data, String> {
    let err = |e: String| format!("{}: {e}", path.display());
    let ext = path.extension().and_then(|e| e.to_str());
    if !matches!(ext, Some("txt" | "bin" | "jsonl")) {
        return Err(err(
            "unknown data file, use .txt for text, .bin for llm.c tokens or .jsonl for conversations".into(),
        ));
    }
    if !path.exists() {
        return Err(format!("cannot find the data file {}", path.display()));
    }
    match ext {
        Some("txt") => std::fs::read_to_string(path)
            .map(Data::Text)
            .map_err(|e| err(crate::io_message(&e))),
        Some("jsonl") if prompts => read_prompts(path).map(Data::Prompts),
        Some("jsonl") => read_chats(path).map(Data::Chats),
        _ => read_tokens(path).map(Data::Tokens).map_err(err),
    }
}

const HEADER: usize = 256 * 4;

/// The magic number and version of llm.c's token files with 16-bit tokens,
/// which it writes for GPT-2, and with 32-bit tokens, which it writes for
/// Llama 3.
const SHORT: [u32; 2] = [20240520, 1];
const LONG: [u32; 2] = [20240801, 7];

/// Reads a token file in the format of `write_datafile` in llm.c's
/// `dev/data/data_common.py`: a header of 256 little-endian `i32` holding
/// a magic number, a version and the number of tokens, then the tokens.
/// They are little-endian `u16` after the magic number 20240520 and the
/// version 1, and little-endian `u32` after 20240801 and the version 7.
/// The tokens are mapped into memory where the system allows it, and
/// otherwise read in chunks, so reading takes little more memory than the
/// tokens.
fn read_tokens(path: &Path) -> Result<Tokens, String> {
    let io = |e: std::io::Error| crate::io_message(&e);
    let mut file = std::fs::File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    if len < HEADER as u64 {
        return Err("too short for the header of an llm.c token file".into());
    }
    let mut head = [0; HEADER];
    file.read_exact(&mut head).map_err(io)?;
    let word = |i: usize| u32::from_le_bytes(head[4 * i..][..4].try_into().unwrap());
    let width = match [word(0), word(1)] {
        SHORT => 2,
        LONG => 4,
        [m, v] if m == SHORT[0] || m == LONG[0] => {
            return Err(format!("unknown token file version {v}"));
        }
        [m, _] => return Err(format!("not an llm.c token file (magic {m})")),
    };
    let n = word(2) as usize;
    let body = len - HEADER as u64;
    if body != (width * n) as u64 {
        return Err(format!(
            "the header gives {n} tokens ({} bytes), but {body} bytes follow it",
            width * n
        ));
    }
    #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
    let mut file = match map::Map::new(file, n, width) {
        Ok(m) => return Ok(Tokens(Store::Mapped(m))),
        Err(file) => file,
    };
    let mut buf = vec![0; 1 << 16];
    let mut read = |n: usize, push: &mut dyn FnMut(&[u8])| {
        let mut done = 0;
        while done < n {
            let k = (n - done).min(buf.len());
            file.read_exact(&mut buf[..k]).map_err(io)?;
            push(&buf[..k]);
            done += k;
        }
        Ok::<(), String>(())
    };
    Ok(match width {
        2 => {
            let mut tokens = Vec::with_capacity(n);
            read(2 * n, &mut |b| {
                tokens.extend(b.as_chunks().0.iter().map(|&c| u16::from_le_bytes(c)))
            })?;
            tokens.into()
        }
        _ => {
            let mut tokens = Vec::with_capacity(n);
            read(4 * n, &mut |b| {
                tokens.extend(b.as_chunks().0.iter().map(|&c| u32::from_le_bytes(c)))
            })?;
            tokens.into()
        }
    })
}

/// Writes `tokens` to `path` as a token file in the format that
/// `read_data` reads. The tokens take 16 bits each, as llm.c writes them
/// for GPT-2, if the vocabulary has at most 65,536 tokens. Otherwise they
/// take 32 bits, as llm.c writes them for Llama 3.
pub fn write_tokens(path: &Path, tokens: &[u32], vocab: usize) -> Result<(), String> {
    let n = i32::try_from(tokens.len()).map_err(|_| "too many tokens for a token file")?;
    let short = vocab <= 1 << 16;
    if let Some(k) = tokens.iter().find(|&&k| k as usize >= vocab) {
        return Err(format!(
            "token {k} is not below the {vocab} tokens of the vocabulary"
        ));
    }
    let [magic, version] = if short { SHORT } else { LONG };
    let width = if short { 2 } else { 4 };
    let mut bytes = Vec::with_capacity(HEADER + width * tokens.len());
    for word in [magic as i32, version as i32, n]
        .into_iter()
        .chain([0; 253])
    {
        bytes.extend(word.to_le_bytes());
    }
    for &k in tokens {
        match short {
            true => bytes.extend((k as u16).to_le_bytes()),
            false => bytes.extend(k.to_le_bytes()),
        }
    }
    crate::write_file(path, |file| {
        file.write_all(&bytes)
            .map_err(|e| format!("{}: {}", path.display(), crate::io_message(&e)))
    })
}

/// A read-only `mmap` of a token file. The file's little-endian tokens are
/// used in place, so this needs a little-endian machine.
#[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
mod map {
    use std::ffi::{c_int, c_void};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;

    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    /// Bytes read at a time when a scan reads the file.
    const CHUNK: usize = 4 << 20;

    pub struct Map {
        ptr: *mut c_void,
        bytes: usize,
        tokens: usize,
        /// The bytes of a token: 2 or 4.
        width: usize,
        file: std::fs::File,
    }

    // The mapping is read-only, so it can be shared between threads.
    unsafe impl Send for Map {}
    unsafe impl Sync for Map {}

    impl Map {
        /// Maps the header and `tokens` tokens of `width` bytes of `file`,
        /// or gives the file back if the system cannot map it.
        pub fn new(file: std::fs::File, tokens: usize, width: usize) -> Result<Map, std::fs::File> {
            let bytes = super::HEADER + width * tokens;
            let fd = file.as_raw_fd();
            let ptr = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_READ, MAP_PRIVATE, fd, 0) };
            // MAP_FAILED is -1.
            if ptr as isize == -1 {
                return Err(file);
            }
            Ok(Map {
                ptr,
                bytes,
                tokens,
                width,
                file,
            })
        }

        /// The position of the first token that is `limit` or more, read
        /// from the file in chunks.
        pub fn first_at_least(&self, limit: usize) -> std::io::Result<Option<usize>> {
            let mut buf = vec![0; CHUNK];
            let mut done = 0;
            let w = self.width;
            while done < self.tokens {
                let n = (self.tokens - done).min(CHUNK / w);
                let chunk = &mut buf[..w * n];
                self.file
                    .read_exact_at(chunk, (super::HEADER + w * done) as u64)?;
                let found = match w {
                    2 => chunk
                        .as_chunks()
                        .0
                        .iter()
                        .position(|&c| u16::from_le_bytes(c) as usize >= limit),
                    _ => chunk
                        .as_chunks()
                        .0
                        .iter()
                        .position(|&c| u32::from_le_bytes(c) as usize >= limit),
                };
                if let Some(i) = found {
                    return Ok(Some(done + i));
                }
                done += n;
            }
            Ok(None)
        }

        pub fn tokens(&self) -> super::Ids<'_> {
            // The header is 1024 bytes and mappings start on a page, so the
            // tokens are aligned.
            unsafe {
                let start = self.ptr.cast::<u8>().add(super::HEADER);
                match self.width {
                    2 => super::Ids::Short(std::slice::from_raw_parts(start.cast(), self.tokens)),
                    _ => super::Ids::Long(std::slice::from_raw_parts(start.cast(), self.tokens)),
                }
            }
        }
    }

    impl Drop for Map {
        fn drop(&mut self) {
            unsafe { munmap(self.ptr, self.bytes) };
        }
    }
}

/// A batch: `b` rows of `t` tokens and the tokens that follow them.
#[derive(Clone, PartialEq, Debug)]
pub struct Batch {
    pub idx: Vec<f64>,
    pub tgt: Vec<f64>,
    /// What `batch.mask` reads: 1 for each target that counts in the
    /// loss and 0 for the others. `None` counts every target.
    pub mask: Option<Vec<f64>>,
    /// What `batch.adv` reads: the weight of each target, such as the
    /// advantage of the reply it is in. `None` gives every target 1.
    pub adv: Option<Vec<f64>>,
}

impl Batch {
    /// The mask of the batch, with every target counted if it has none.
    pub fn mask(&self) -> std::borrow::Cow<'_, [f64]> {
        match &self.mask {
            Some(m) => m.into(),
            None => vec![1.0; self.tgt.len()].into(),
        }
    }

    /// The weights of the batch, 1 for every target if it has none.
    pub fn adv(&self) -> std::borrow::Cow<'_, [f64]> {
        match &self.adv {
            Some(a) => a.into(),
            None => vec![1.0; self.tgt.len()].into(),
        }
    }
}

/// The batch whose row `r` is the window of `t` tokens at `starts[r]`.
pub fn batch(tokens: &Tokens, t: usize, starts: &[usize]) -> Batch {
    fn window<K: Copy + Into<f64>>(
        tokens: &[K],
        t: usize,
        starts: &[usize],
        off: usize,
    ) -> Vec<f64> {
        starts
            .iter()
            .flat_map(|&s| &tokens[s + off..s + off + t])
            .map(|&k| k.into())
            .collect()
    }
    let window = |off| match tokens.ids() {
        Ids::Short(s) => window(s, t, starts, off),
        Ids::Long(s) => window(s, t, starts, off),
    };
    Batch {
        idx: window(0),
        tgt: window(1),
        mask: None,
        adv: None,
    }
}

/// SplitMix64. Picks the training windows and the sampled characters, so a
/// seed fixes both.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A uniform value in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize
    }
}
