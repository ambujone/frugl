//! Character-level text data and batches.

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

/// Reads a data file named in a `train` block. Only text files are
/// supported: they are read as characters.
pub fn read_text(path: &Path) -> Result<String, String> {
    if path.extension().is_none_or(|e| e != "txt") {
        return Err(format!(
            "{}: only .txt files are supported, read as characters",
            path.display()
        ));
    }
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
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
