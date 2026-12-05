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
    Tokens(Vec<u16>),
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
            .map_err(|e| err(e.to_string())),
        _ => read_tokens(path).map(Data::Tokens).map_err(err),
    }
}

/// Reads a token file in the format of `write_datafile` in llm.c's
/// `dev/data/data_common.py`: a header of 256 little-endian `i32` holding
/// the magic number 20240520, the version 1 and the number of tokens, then
/// the tokens as little-endian `u16`. The tokens are read in chunks, so
/// reading takes little more memory than the tokens.
fn read_tokens(path: &Path) -> Result<Vec<u16>, String> {
    const HEADER: usize = 256 * 4;
    let io = |e: std::io::Error| e.to_string();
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
    Ok(tokens)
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
