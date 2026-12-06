//! Training data, read as characters or as llm.c token files, and batches.

use std::io::Read;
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
    pub fn encode(&self, text: &str) -> Result<Vec<u16>, char> {
        text.chars()
            .map(|c| {
                self.chars
                    .binary_search(&c)
                    .map(|i| i as u16)
                    .map_err(|_| c)
            })
            .collect()
    }

    pub fn decode(&self, tokens: &[u16]) -> String {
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
}

/// Token ids, in memory or mapped from a token file. Mapping a large
/// token file lets the system page it in as batches read it, and drop it
/// again, instead of holding all of it in memory.
pub struct Tokens(Store);

enum Store {
    Owned(Vec<u16>),
    #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
    Mapped(map::Map),
}

impl std::ops::Deref for Tokens {
    type Target = [u16];

    fn deref(&self) -> &[u16] {
        match &self.0 {
            Store::Owned(v) => v,
            #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
            Store::Mapped(m) => m.tokens(),
        }
    }
}

impl Tokens {
    /// The position of the first token that is `limit` or more. A mapped
    /// token file is scanned with reads instead of through the mapping,
    /// so its pages stay in the system's file cache and take none of this
    /// process's memory.
    pub(crate) fn first_at_least(&self, limit: usize) -> Result<Option<usize>, String> {
        match &self.0 {
            Store::Owned(v) => Ok(v.iter().position(|&k| k as usize >= limit)),
            #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
            Store::Mapped(m) => m.first_at_least(limit).map_err(|e| crate::io_message(&e)),
        }
    }
}

impl From<Vec<u16>> for Tokens {
    fn from(v: Vec<u16>) -> Tokens {
        Tokens(Store::Owned(v))
    }
}

impl Clone for Tokens {
    fn clone(&self) -> Tokens {
        self.to_vec().into()
    }
}

impl PartialEq for Tokens {
    fn eq(&self, other: &Tokens) -> bool {
        **self == **other
    }
}

impl std::fmt::Debug for Tokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

/// Reads a data file named in a `train` block: a `.txt` file as text, or a
/// `.bin` file of GPT-2 tokens as llm.c writes them.
pub fn read_data(path: &Path) -> Result<Data, String> {
    let err = |e: String| format!("{}: {e}", path.display());
    let ext = path.extension().and_then(|e| e.to_str());
    if !matches!(ext, Some("txt" | "bin")) {
        return Err(err(
            "unknown data file, use .txt for text or .bin for llm.c tokens".into(),
        ));
    }
    if !path.exists() {
        return Err(format!("cannot find the data file {}", path.display()));
    }
    match ext {
        Some("txt") => std::fs::read_to_string(path)
            .map(Data::Text)
            .map_err(|e| err(crate::io_message(&e))),
        _ => read_tokens(path).map(Data::Tokens).map_err(err),
    }
}

const HEADER: usize = 256 * 4;

/// Reads a token file in the format of `write_datafile` in llm.c's
/// `dev/data/data_common.py`: a header of 256 little-endian `i32` holding
/// the magic number 20240520, the version 1 and the number of tokens, then
/// the tokens as little-endian `u16`. The tokens are mapped into memory
/// where the system allows it, and otherwise read in chunks, so reading
/// takes little more memory than the tokens.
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
    match word(0) {
        20240520 => {}
        20240801 => return Err("llama-3 token files are not supported, only GPT-2".into()),
        m => return Err(format!("not an llm.c token file (magic {m})")),
    }
    if word(1) != 1 {
        return Err(format!("unknown token file version {}", word(1)));
    }
    let n = word(2) as usize;
    let body = len - HEADER as u64;
    if body != 2 * n as u64 {
        return Err(format!(
            "the header gives {n} tokens ({} bytes), but {body} bytes follow it",
            2 * n as u64
        ));
    }
    #[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
    let mut file = match map::Map::new(file, n) {
        Ok(m) => return Ok(Tokens(Store::Mapped(m))),
        Err(file) => file,
    };
    let mut tokens = Vec::with_capacity(n);
    let mut buf = vec![0; 1 << 16];
    while tokens.len() < n {
        let k = (2 * (n - tokens.len())).min(buf.len());
        file.read_exact(&mut buf[..k]).map_err(io)?;
        tokens.extend(
            buf[..k]
                .as_chunks()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c)),
        );
    }
    Ok(tokens.into())
}

/// Writes `tokens` to `path` as a token file in the format that
/// `read_data` reads.
pub fn write_tokens(path: &Path, tokens: &[u16]) -> Result<(), String> {
    let n = i32::try_from(tokens.len()).map_err(|_| "too many tokens for a token file")?;
    let mut bytes = Vec::with_capacity(HEADER + 2 * tokens.len());
    for word in [20240520, 1, n].into_iter().chain([0; 253]) {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
    std::fs::write(path, bytes)
        .map_err(|e| format!("{}: {}", path.display(), crate::io_message(&e)))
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
        file: std::fs::File,
    }

    // The mapping is read-only, so it can be shared between threads.
    unsafe impl Send for Map {}
    unsafe impl Sync for Map {}

    impl Map {
        /// Maps the header and `tokens` tokens of `file`, or gives the file
        /// back if the system cannot map it.
        pub fn new(file: std::fs::File, tokens: usize) -> Result<Map, std::fs::File> {
            let bytes = super::HEADER + 2 * tokens;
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
                file,
            })
        }

        /// The position of the first token that is `limit` or more, read
        /// from the file in chunks.
        pub fn first_at_least(&self, limit: usize) -> std::io::Result<Option<usize>> {
            let mut buf = vec![0; CHUNK];
            let mut done = 0;
            while done < self.tokens {
                let n = (self.tokens - done).min(CHUNK / 2);
                let chunk = &mut buf[..2 * n];
                self.file
                    .read_exact_at(chunk, (super::HEADER + 2 * done) as u64)?;
                let found = chunk
                    .as_chunks()
                    .0
                    .iter()
                    .position(|&c| u16::from_le_bytes(c) as usize >= limit);
                if let Some(i) = found {
                    return Ok(Some(done + i));
                }
                done += n;
            }
            Ok(None)
        }

        pub fn tokens(&self) -> &[u16] {
            // The header is 1024 bytes and mappings start on a page, so the
            // tokens are aligned.
            unsafe {
                let start = self.ptr.cast::<u8>().add(super::HEADER).cast::<u16>();
                std::slice::from_raw_parts(start, self.tokens)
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
}

/// The batch whose row `r` is the window of `t` tokens at `starts[r]`.
pub fn batch(tokens: &[u16], t: usize, starts: &[usize]) -> Batch {
    let window = |off: usize| {
        starts
            .iter()
            .flat_map(|&s| &tokens[s + off..s + off + t])
            .map(|&k| k as f64)
            .collect()
    };
    Batch {
        idx: window(0),
        tgt: window(1),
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
