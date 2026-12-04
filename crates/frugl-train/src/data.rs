//! Training data, read as characters or as llm.c token files, and batches.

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
    Tokens(Vec<u32>),
}

/// Reads a data file named in a `train` block: a `.txt` file as text, or a
/// `.bin` file of GPT-2 tokens as llm.c writes them.
pub fn read_data(path: &Path) -> Result<Data, String> {
    let err = |e: String| format!("{}: {e}", path.display());
    match path.extension().and_then(|e| e.to_str()) {
        Some("txt") => std::fs::read_to_string(path)
            .map(Data::Text)
            .map_err(|e| err(e.to_string())),
        Some("bin") => {
            let bytes = std::fs::read(path).map_err(|e| err(e.to_string()))?;
            parse_tokens(&bytes).map(Data::Tokens).map_err(err)
        }
        _ => Err(err(
            "unknown data file, use .txt for text or .bin for llm.c tokens".into(),
        )),
    }
}

/// Parses a token file in the format of `write_datafile` in llm.c's
/// `dev/data/data_common.py`: a header of 256 little-endian `i32` holding
/// the magic number 20240520, the version 1 and the number of tokens, then
/// the tokens as little-endian `u16`.
fn parse_tokens(bytes: &[u8]) -> Result<Vec<u32>, String> {
    const HEADER: usize = 256 * 4;
    if bytes.len() < HEADER {
        return Err("too short for the header of an llm.c token file".into());
    }
    let word = |i: usize| u32::from_le_bytes(bytes[4 * i..][..4].try_into().unwrap());
    match word(0) {
        20240520 => {}
        20240801 => return Err("llama-3 token files are not supported, only GPT-2".into()),
        m => return Err(format!("not an llm.c token file (magic {m})")),
    }
    if word(1) != 1 {
        return Err(format!("unknown token file version {}", word(1)));
    }
    let n = word(2) as usize;
    let body = &bytes[HEADER..];
    if body.len() != 2 * n {
        return Err(format!(
            "the header gives {n} tokens ({} bytes), but {} bytes follow it",
            2 * n,
            body.len()
        ));
    }
    Ok(body
        .as_chunks()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c) as u32)
        .collect())
}

/// A batch: `b` rows of `t` tokens and the tokens that follow them.
#[derive(Clone, PartialEq, Debug)]
pub struct Batch {
    pub idx: Vec<f64>,
    pub tgt: Vec<f64>,
}

/// The batch whose row `r` is the window of `t` tokens at `starts[r]`.
pub fn batch(tokens: &[u32], t: usize, starts: &[usize]) -> Batch {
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
