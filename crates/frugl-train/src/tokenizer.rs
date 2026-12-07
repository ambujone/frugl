//! Tokenizers for models trained on token files: llm.c's GPT-2 tokenizer
//! file, which turns token ids into text, a Hugging Face `tokenizer.json`
//! with a byte-level BPE model, and the byte-pair encoding that turns text
//! into token ids.

use crate::json::Json;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

/// The bytes of every token of a byte-level BPE vocabulary.
///
/// llm.c's `gpt2_tokenizer.bin` has no merge list. Encoding does not need
/// one, because GPT-2 numbers its tokens in merge order. A `tokenizer.json`
/// lists its merges and encoding follows them.
#[derive(Clone, PartialEq, Debug)]
pub struct Tokenizer {
    /// The bytes of token `i`.
    pub tokens: Vec<Vec<u8>>,
    /// The end-of-text token, which comes before every document.
    pub eot: u32,
    /// What a `tokenizer.json` gives besides the tokens.
    bpe: Option<Bpe>,
}

/// The encoding rules of a `tokenizer.json`.
#[derive(Clone, PartialEq, Debug)]
struct Bpe {
    /// For each pair of tokens that merge, the rank of the merge and the
    /// token it gives. The lowest rank merges first.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// The token of each single byte, for the bytes that have one.
    bytes: Vec<Option<u32>>,
    /// Whether the text is put in Unicode normalization form C first.
    nfc: bool,
    /// How the text is split into words.
    split: Split,
    /// The added tokens, such as `<|endoftext|>`, as text and id. Their
    /// text in a string becomes the token.
    added: Vec<(String, u32)>,
}

/// The pattern that splits text into words.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Split {
    /// GPT-2's pattern. With `digits` every number character is a word of
    /// its own first, as the `Digits` pre-tokenizer with
    /// `individual_digits` makes it.
    Gpt2 { digits: bool },
    /// Qwen2's pattern, which `qwen2_word_len` describes.
    Qwen2,
}

/// The pattern of the `Split` pre-tokenizer in Qwen2's `tokenizer.json`.
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl Tokenizer {
    /// Reads llm.c's `gpt2_tokenizer.bin` or a Hugging Face
    /// `tokenizer.json`, which starts with `{`.
    pub fn read(path: &Path) -> Result<Tokenizer, String> {
        let err = |e: String| format!("{}: {e}", path.display());
        let bytes = std::fs::read(path).map_err(|e| err(crate::io_message(&e)))?;
        let json = bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{');
        match json {
            true => Tokenizer::parse_json(&bytes),
            false => Tokenizer::parse(&bytes),
        }
        .map_err(err)
    }

    /// Parses the format of `write_tokenizer` in llm.c's `train_gpt2.py`: a
    /// header of 256 little-endian `u32` holding the magic number 20240328,
    /// the version and the number of tokens, then each token as one byte
    /// giving its length and that many bytes. Version 2 gives the
    /// end-of-text token in the fourth word. Version 1 has none and
    /// llm.c takes GPT-2's 50257 tokens with end-of-text 50256.
    pub fn parse(bytes: &[u8]) -> Result<Tokenizer, String> {
        const HEADER: usize = 256 * 4;
        let Some((head, mut rest)) = bytes.split_at_checked(HEADER) else {
            return Err("too short for the header of an llm.c tokenizer file".into());
        };
        let word = |i: usize| u32::from_le_bytes(head[4 * i..][..4].try_into().unwrap());
        if word(0) != 20240328 {
            return Err(format!("not an llm.c tokenizer file (magic {})", word(0)));
        }
        let n = word(2) as usize;
        let eot = match word(1) {
            1 if n == 50257 => 50256,
            1 => return Err(format!("a version 1 tokenizer has 50257 tokens, not {n}")),
            2 => word(3) as usize,
            v => return Err(format!("unknown tokenizer file version {v}")),
        };
        if eot >= n {
            return Err(format!("end-of-text token {eot} is not below {n}"));
        }
        let mut tokens = Vec::with_capacity(n);
        for i in 0..n {
            let token = rest
                .split_first()
                .and_then(|(&len, r)| r.split_at_checked(len as usize).filter(|_| len > 0));
            let Some((token, r)) = token else {
                return Err(format!("token {i} is empty or cut off"));
            };
            tokens.push(token.to_vec());
            rest = r;
        }
        if !rest.is_empty() {
            return Err(format!("{} bytes follow the last token", rest.len()));
        }
        Ok(Tokenizer {
            tokens,
            eot: eot as u32,
            bpe: None,
        })
    }

    /// Parses a Hugging Face `tokenizer.json` with a byte-level BPE model,
    /// the kind GPT-2, SmolLM2 and Qwen2 have: no normalizer or `NFC`, a
    /// pre-tokenizer and a `BPE` model with its vocabulary and merges. The
    /// pre-tokenizer is `ByteLevel` that splits words by GPT-2's pattern,
    /// maybe after a `Digits` pre-tokenizer that makes every digit a word,
    /// or Qwen2's `Split` before a `ByteLevel` that does not split.
    /// Anything else is an error.
    ///
    /// A token of the vocabulary is written with one character for each
    /// byte: the byte's own character if it prints, or else a character
    /// from U+0100 on. An added token is its text. The end-of-text token
    /// is the added token `<|endoftext|>`. The post-processor, which may
    /// put tokens around a text, is not applied.
    pub fn parse_json(text: &[u8]) -> Result<Tokenizer, String> {
        let unsupported = |what: &str| {
            format!(
                "{what}: frugl reads a tokenizer.json with a byte-level BPE model, as GPT-2's or Qwen2's"
            )
        };
        let root = Json::parse(text)?;
        let kind = |v: &Json| v.get("type").and_then(Json::as_str).map(str::to_string);
        let is = |v: &Json, name: &str, want: bool| match v.get(name) {
            Some(Json::Bool(b)) => *b == want,
            None => true,
            Some(_) => false,
        };
        let nfc = match root.get("normalizer") {
            None => false,
            Some(n) if kind(n).as_deref() == Some("NFC") => true,
            Some(_) => {
                return Err(unsupported(
                    "the tokenizer has a normalizer other than `NFC`",
                ));
            }
        };
        let pre = root.get("pre_tokenizer");
        let steps: Vec<&Json> = match pre {
            Some(p) if kind(p).as_deref() == Some("Sequence") => match p.get("pretokenizers") {
                Some(Json::Arr(steps)) => steps.iter().collect(),
                _ => return Err("bad tokenizer.json: `pretokenizers` is not an array".into()),
            },
            Some(p) => vec![p],
            None => Vec::new(),
        };
        let byte_level = |p: &Json, regex: bool| {
            kind(p).as_deref() == Some("ByteLevel")
                && is(p, "add_prefix_space", false)
                && match regex {
                    true => is(p, "use_regex", true),
                    false => p.get("use_regex") == Some(&Json::Bool(false)),
                }
        };
        let digit = |p: &Json| {
            kind(p).as_deref() == Some("Digits")
                && p.get("individual_digits") == Some(&Json::Bool(true))
        };
        let qwen2 = |p: &Json| {
            kind(p).as_deref() == Some("Split")
                && p.get("pattern")
                    .and_then(|r| r.get("Regex"))
                    .and_then(Json::as_str)
                    == Some(QWEN2_PATTERN)
                && p.get("behavior").and_then(Json::as_str) == Some("Isolated")
                && is(p, "invert", false)
        };
        let split = match steps[..] {
            [p] if byte_level(p, true) => Split::Gpt2 { digits: false },
            [d, p] if digit(d) && byte_level(p, true) => Split::Gpt2 { digits: true },
            [q, p] if qwen2(q) && byte_level(p, false) => Split::Qwen2,
            _ => {
                return Err(unsupported(
                    "the pre-tokenizer is not `ByteLevel` without a prefix space, \
                     alone or after `Digits` with `individual_digits`, \
                     or Qwen2's `Split` before `ByteLevel`",
                ));
            }
        };
        let model = root.get("model").ok_or("bad tokenizer.json: no `model`")?;
        // Older files give the model no type and one with merges is BPE.
        let bpe = match kind(model) {
            Some(k) => k == "BPE",
            None => model.get("merges").is_some(),
        };
        if !bpe {
            return Err(unsupported("the model is not `BPE`"));
        }
        for part in ["continuing_subword_prefix", "end_of_word_suffix", "dropout"] {
            if model.get(part).is_some_and(|v| v.as_str() != Some("")) {
                return Err(unsupported(&format!("the model has `{part}`")));
            }
        }
        for flag in ["byte_fallback", "ignore_merges"] {
            if !is(model, flag, false) {
                return Err(unsupported(&format!("the model has `{flag}`")));
            }
        }
        let Some(Json::Obj(vocab)) = model.get("vocab") else {
            return Err("bad tokenizer.json: the model has no `vocab` object".into());
        };

        // The text and id of every token: the vocabulary, then the added
        // tokens, which may repeat entries of the vocabulary.
        let mut added = Vec::new();
        if let Some(Json::Arr(list)) = root.get("added_tokens") {
            for a in list {
                let (Some(text), Some(id)) = (
                    a.get("content").and_then(Json::as_str),
                    a.get("id").and_then(Json::as_u64),
                ) else {
                    return Err(
                        "bad tokenizer.json: an added token has no `content` or `id`".into(),
                    );
                };
                if text.is_empty()
                    || ["single_word", "lstrip", "rstrip"]
                        .iter()
                        .any(|f| !is(a, f, false))
                {
                    return Err(unsupported(&format!(
                        "the added token {text:?} is empty or has `single_word`, `lstrip` or `rstrip`"
                    )));
                }
                added.push((text.to_string(), id));
            }
        }
        let n = vocab
            .len()
            .max(added.iter().map(|a| a.1 as usize + 1).max().unwrap_or(0));
        if n > u32::MAX as usize {
            return Err(format!("bad tokenizer.json: {n} tokens"));
        }
        let unmap = byte_chars();
        let mut tokens: Vec<Option<Vec<u8>>> = vec![None; n];
        let mut ids = HashMap::with_capacity(vocab.len());
        for (text, id) in vocab {
            let id = id.as_u64().filter(|&id| id < n as u64);
            let id = id.ok_or_else(|| {
                format!("bad tokenizer.json: the id of token {text:?} is not below {n}")
            })? as usize;
            if added.iter().any(|a| a.1 == id as u64) {
                continue;
            }
            let bytes: Option<Vec<u8>> = text.chars().map(|c| unmap.get(&c).copied()).collect();
            let bytes = bytes.filter(|b| !b.is_empty()).ok_or_else(|| {
                unsupported(&format!(
                    "token {text:?} is not written as byte-level characters"
                ))
            })?;
            if tokens[id].replace(bytes).is_some() {
                return Err(format!("bad tokenizer.json: two tokens have the id {id}"));
            }
            ids.insert(text.as_str(), id as u32);
        }
        for (text, id) in &added {
            tokens[*id as usize] = Some(text.clone().into_bytes());
        }
        let tokens: Vec<Vec<u8>> = match tokens.iter().position(Option::is_none) {
            Some(i) => return Err(format!("bad tokenizer.json: no token has the id {i}")),
            None => tokens.into_iter().flatten().collect(),
        };
        let eot = added.iter().find(|a| a.0 == "<|endoftext|>");
        let eot = eot
            .ok_or_else(|| unsupported("no added token `<|endoftext|>`"))?
            .1 as u32;

        let Some(Json::Arr(list)) = model.get("merges") else {
            return Err("bad tokenizer.json: the model has no `merges` array".into());
        };
        let mut merges = HashMap::with_capacity(list.len());
        for (rank, m) in list.iter().enumerate() {
            // A merge is `"a b"` or `["a", "b"]`.
            let pair = match m {
                Json::Str(s) => s.split_once(' '),
                Json::Arr(p) => match &p[..] {
                    [Json::Str(a), Json::Str(b)] => Some((a.as_str(), b.as_str())),
                    _ => None,
                },
                _ => None,
            };
            let found = pair.and_then(|(a, b)| {
                let joined = format!("{a}{b}");
                Some(((*ids.get(a)?, *ids.get(b)?), *ids.get(joined.as_str())?))
            });
            let (pair, id) = found.ok_or_else(|| {
                format!("bad tokenizer.json: merge {rank} is not two tokens that join to a token")
            })?;
            merges.entry(pair).or_insert((rank as u32, id));
        }
        let mut bytes = vec![None; 256];
        for (c, b) in &unmap {
            bytes[*b as usize] = ids.get(&*c.encode_utf8(&mut [0; 4])).copied();
        }
        // The longest added token that starts at a position is the match.
        let mut added: Vec<(String, u32)> =
            added.into_iter().map(|(t, id)| (t, id as u32)).collect();
        added.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        Ok(Tokenizer {
            tokens,
            eot,
            bpe: Some(Bpe {
                merges,
                bytes,
                nfc,
                split,
                added,
            }),
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The text of `tokens`. A character can span tokens, so the bytes are
    /// joined before they are read as UTF-8. Bytes that do not form
    /// UTF-8 become U+FFFD.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|&t| &self.tokens[t as usize])
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// An encoder that turns text into the tokens of this vocabulary.
    pub fn encoder(&self) -> Encoder<'_> {
        let mut ids = HashMap::new();
        if self.bpe.is_none() {
            ids.reserve(self.tokens.len());
            for (i, t) in self.tokens.iter().enumerate() {
                if i != self.eot as usize {
                    ids.entry(t.as_slice()).or_insert(i as u32);
                }
            }
        }
        Encoder { tokens: self, ids }
    }
}

/// The byte of each character that a byte-level vocabulary writes a byte
/// as, the inverse of `bytes_to_unicode` in OpenAI's `encoder.py`: a byte
/// that prints in Latin-1 is its own character and the others are the
/// characters from U+0100 on, in byte order.
fn byte_chars() -> HashMap<char, u8> {
    let prints = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut next = 0x100;
    (0..=255u8)
        .map(|b| {
            let c = if prints(b) {
                b as u32
            } else {
                next += 1;
                next - 1
            };
            (char::from_u32(c).unwrap(), b)
        })
        .collect()
}

/// Byte-pair encoding over the tokens of a `Tokenizer`.
pub struct Encoder<'a> {
    tokens: &'a Tokenizer,
    /// For llm.c's tokenizer file, the id of each token's bytes, without
    /// the end-of-text token.
    ids: HashMap<&'a [u8], u32>,
}

impl Encoder<'_> {
    /// The tokens of `text` in the tokenizer's byte-pair encoding.
    ///
    /// The text is split into words by GPT-2's pattern and each word
    /// starts as one token per byte. Then pairs of neighbors merge into
    /// one token, the earliest merge of the vocabulary first and the
    /// leftmost pair first, until no two neighbors merge.
    ///
    /// For llm.c's tokenizer file the tokens are the ones tiktoken's
    /// `gpt2` encoding gives. The file lists no merges, but GPT-2's ids
    /// are in merge order: after the 256 single bytes, token `256 + i` is
    /// the result of merge `i` of its `vocab.bpe`. So the pair whose
    /// joined bytes are the token with the lowest id is the earliest
    /// merge. The end-of-text token is never among the tokens: its text
    /// encodes as ordinary characters.
    ///
    /// For a `tokenizer.json` the tokens are the ones Hugging Face's
    /// tokenizer gives without its post-processor. The text of an added
    /// token, such as `<|endoftext|>`, becomes that token. The text
    /// between added tokens is normalized and split into words on its own.
    ///
    /// Fails with the first character that has a byte without a token.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, char> {
        let Some(bpe) = &self.tokens.bpe else {
            let mut out = Vec::new();
            self.encode_plain(text, &mut out)?;
            return Ok(out);
        };
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // The first added token in the rest of the text.
            let found = rest.char_indices().find_map(|(i, _)| {
                let a = bpe.added.iter().find(|a| rest[i..].starts_with(&a.0))?;
                Some((i, a))
            });
            let plain = found.map_or(rest.len(), |f| f.0);
            self.encode_plain(&rest[..plain], &mut out)?;
            rest = &rest[plain..];
            if let Some((_, (text, id))) = found {
                out.push(*id);
                rest = &rest[text.len()..];
            }
        }
        Ok(out)
    }

    /// Appends the tokens of `text`, in which no added token is looked for.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<(), char> {
        let bpe = self.tokens.bpe.as_ref();
        let text = match bpe {
            Some(b) if b.nfc => crate::nfc::nfc(text),
            _ => Cow::Borrowed(text),
        };
        let split = bpe.map_or(Split::Gpt2 { digits: false }, |b| b.split);
        let mut rest = &*text;
        if split == Split::Qwen2 {
            while !rest.is_empty() {
                let (word, r) = rest.split_at(qwen2_word_len(rest));
                rest = r;
                self.encode_word(word, out)?;
            }
            return Ok(());
        }
        let digits = split == Split::Gpt2 { digits: true };
        while !rest.is_empty() {
            // With `digits`, a number character is a piece of its own and
            // the words of a piece end where the piece ends.
            let piece = match digits {
                true => {
                    let first = rest.chars().next().unwrap();
                    match first.is_numeric() {
                        true => first.len_utf8(),
                        false => rest.find(char::is_numeric).unwrap_or(rest.len()),
                    }
                }
                false => rest.len(),
            };
            let (mut piece, r) = rest.split_at(piece);
            rest = r;
            while !piece.is_empty() {
                let (word, r) = piece.split_at(word_len(piece));
                piece = r;
                self.encode_word(word, out)?;
            }
        }
        Ok(())
    }

    /// Appends the tokens of one word.
    fn encode_word(&self, word: &str, out: &mut Vec<u32>) -> Result<(), char> {
        let tokens = &self.tokens.tokens;
        let bpe = self.tokens.bpe.as_ref();
        let start = out.len();
        for (i, b) in word.bytes().enumerate() {
            let id = match bpe {
                Some(bpe) => bpe.bytes[b as usize],
                None => self.ids.get([b].as_slice()).copied(),
            };
            let Some(id) = id else {
                let at = (0..=i).rfind(|&i| word.is_char_boundary(i)).unwrap();
                return Err(word[at..].chars().next().unwrap());
            };
            out.push(id);
        }
        let mut joined = Vec::new();
        loop {
            // The leftmost pair with the earliest merge. Without a merge
            // list, the id of the merged token is its rank.
            let best = (start..out.len() - 1)
                .filter_map(|i| match bpe {
                    Some(bpe) => {
                        let (rank, id) = *bpe.merges.get(&(out[i], out[i + 1]))?;
                        Some((rank, i, id))
                    }
                    None => {
                        joined.clear();
                        joined.extend_from_slice(&tokens[out[i] as usize]);
                        joined.extend_from_slice(&tokens[out[i + 1] as usize]);
                        let id = *self.ids.get(joined.as_slice())?;
                        Some((id, i, id))
                    }
                })
                .min();
            let Some((_, i, id)) = best else { break };
            out[i] = id;
            out.remove(i + 1);
        }
        Ok(())
    }
}

/// The length in bytes of the first word of `s`, which is not empty, as
/// GPT-2's pattern splits it:
///
/// ```text
/// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
/// ```
///
/// A word is a contraction ending, or a run of letters, of digits or of
/// other characters with at most one space before it, or a run of
/// whitespace. Whitespace before a word leaves its last character to that
/// word, which takes it if it is a space.
fn word_len(s: &str) -> usize {
    for c in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        if s.starts_with(c) {
            return c.len();
        }
    }
    let run = |from: usize, class: Class| {
        let end = s[from..].find(|c| Class::of(c) != class);
        end.map_or(s.len(), |end| from + end)
    };
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    let class = Class::of(first);
    if class != Class::Space {
        return run(0, class);
    }
    match chars.next().map(Class::of) {
        Some(next) if first == ' ' && next != Class::Space => return run(1, next),
        _ => {}
    }
    let end = run(0, Class::Space);
    let last = s[..end].chars().next_back().unwrap().len_utf8();
    if end < s.len() && last < end {
        end - last
    } else {
        end
    }
}

/// The length in bytes of the first word of `s`, which is not empty, as
/// the pattern of Qwen2's `tokenizer.json` splits it:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
///
/// A word is a contraction ending in either case, a run of letters with
/// at most one character before it that is no letter, number or line
/// break, a single number, a run of other characters with at most one
/// space before it and the line breaks after it, or whitespace. Whitespace
/// up to its last line break is a word. Other whitespace leaves its last
/// character to the next word, unless the text ends there.
fn qwen2_word_len(s: &str) -> usize {
    if let Some(n) = contraction(s) {
        return n;
    }
    let run = |from: usize, class: Class| {
        let end = s[from..].find(|c| Class::of(c) != class);
        end.map_or(s.len(), |end| from + end)
    };
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    let second = chars.next().map(Class::of);
    let line_break = |c: char| c == '\r' || c == '\n';
    // Other characters from `from` on and the line breaks after them.
    let others = |from: usize| {
        let end = run(from, Class::Other);
        end + s[end..].find(|c| !line_break(c)).unwrap_or(s.len() - end)
    };
    match Class::of(first) {
        Class::Letter => run(0, Class::Letter),
        Class::Number => first.len_utf8(),
        _ if !line_break(first) && second == Some(Class::Letter) => {
            run(first.len_utf8(), Class::Letter)
        }
        Class::Other => others(0),
        Class::Space if first == ' ' && second == Some(Class::Other) => others(1),
        Class::Space => {
            let end = run(0, Class::Space);
            if let Some(i) = s[..end].rfind(line_break) {
                return i + 1;
            }
            let last = s[..end].chars().next_back().unwrap().len_utf8();
            if end < s.len() && last < end {
                end - last
            } else {
                end
            }
        }
    }
}

/// The length of the contraction ending that starts `s`, if any. Each
/// letter matches in either case. The long s U+017F, which Unicode folds
/// to `s`, does not match: tokenizers' regex engine does not fold it here.
fn contraction(s: &str) -> Option<usize> {
    let rest = s.strip_prefix('\'')?.as_bytes();
    ["s", "t", "re", "ve", "m", "ll", "d"]
        .iter()
        .find(|e| rest.len() >= e.len() && rest[..e.len()].eq_ignore_ascii_case(e.as_bytes()))
        .map(|e| 1 + e.len())
}

/// The character classes of GPT-2's pattern.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Class {
    /// `\p{L}`
    Letter,
    /// `\p{N}`
    Number,
    /// `\s`
    Space,
    Other,
}

impl Class {
    /// Rust's `is_numeric` is `\p{N}` and `is_whitespace` is `\s`.
    /// `is_alphabetic` is wider than `\p{L}`: it also takes letter
    /// numbers such as the Roman numeral U+2167, which are numbers, and
    /// the marks of `ALPHABETIC_MARKS`.
    fn of(c: char) -> Class {
        if c.is_whitespace() {
            Class::Space
        } else if c.is_numeric() {
            Class::Number
        } else if c.is_alphabetic() && !alphabetic_mark(c) {
            Class::Letter
        } else {
            Class::Other
        }
    }
}

/// Whether `c` is a combining mark or symbol that Unicode calls alphabetic
/// though it is no letter, such as the Devanagari vowel sign U+093E or the
/// circled letter U+24B6.
fn alphabetic_mark(c: char) -> bool {
    ALPHABETIC_MARKS.partition_point(|&b| b <= c as u32) % 2 == 1
}

/// The ranges of `alphabetic_mark` as `start, end, start, end, ...`, each
/// end exclusive: the characters with Unicode's Other_Alphabetic property,
/// as of Unicode 17. A range may also cover characters that are not
/// alphabetic at all. With it the classes match tiktoken's for every
/// character of Unicode 16, the version of tiktoken 0.14. A newer
/// character is classed by the Unicode version of the Rust toolchain.
#[rustfmt::skip]
const ALPHABETIC_MARKS: [u32; 458] = [
    0x345, 0x370, 0x5B0, 0x5C8, 0x610, 0x61B, 0x64B, 0x660, 0x670, 0x671,
    0x6D6, 0x6E5, 0x6E7, 0x6EE, 0x711, 0x712, 0x730, 0x740, 0x7A6, 0x7B1,
    0x816, 0x818, 0x81B, 0x824, 0x825, 0x828, 0x829, 0x82D, 0x897, 0x898,
    0x8D4, 0x904, 0x93A, 0x93C, 0x93E, 0x950, 0x955, 0x958, 0x962, 0x964,
    0x981, 0x984, 0x9BE, 0x9C5, 0x9C7, 0x9C9, 0x9CB, 0x9CD, 0x9D7, 0x9D8,
    0x9E2, 0x9E4, 0xA01, 0xA04, 0xA3E, 0xA43, 0xA47, 0xA49, 0xA4B, 0xA4D,
    0xA51, 0xA52, 0xA70, 0xA72, 0xA75, 0xA76, 0xA81, 0xA84, 0xABE, 0xAC6,
    0xAC7, 0xACA, 0xACB, 0xACD, 0xAE2, 0xAE4, 0xAFA, 0xAFD, 0xB01, 0xB04,
    0xB3E, 0xB45, 0xB47, 0xB49, 0xB4B, 0xB4D, 0xB56, 0xB58, 0xB62, 0xB64,
    0xB82, 0xB83, 0xBBE, 0xBC3, 0xBC6, 0xBC9, 0xBCA, 0xBCD, 0xBD7, 0xBD8,
    0xC00, 0xC05, 0xC3E, 0xC45, 0xC46, 0xC49, 0xC4A, 0xC4D, 0xC55, 0xC57,
    0xC62, 0xC64, 0xC81, 0xC84, 0xCBE, 0xCC5, 0xCC6, 0xCC9, 0xCCA, 0xCCD,
    0xCD5, 0xCD7, 0xCE2, 0xCE4, 0xCF3, 0xCF4, 0xD00, 0xD04, 0xD3E, 0xD45,
    0xD46, 0xD49, 0xD4A, 0xD4D, 0xD57, 0xD58, 0xD62, 0xD64, 0xD81, 0xD84,
    0xDCF, 0xDD5, 0xDD6, 0xDD7, 0xDD8, 0xDE0, 0xDF2, 0xDF4, 0xE31, 0xE32,
    0xE34, 0xE3B, 0xE4D, 0xE4E, 0xEB1, 0xEB2, 0xEB4, 0xEBD, 0xECD, 0xECE,
    0xF71, 0xF84, 0xF8D, 0xF98, 0xF99, 0xFBD, 0x102B, 0x103F, 0x1056,
    0x105A, 0x105E, 0x1061, 0x1062, 0x1065, 0x1067, 0x106E, 0x1071, 0x1075,
    0x1082, 0x108E, 0x108F, 0x109E, 0x1712, 0x1714, 0x1732, 0x1734, 0x1752,
    0x1754, 0x1772, 0x1774, 0x17B6, 0x17C9, 0x1885, 0x1887, 0x18A9, 0x18AA,
    0x1920, 0x192C, 0x1930, 0x1939, 0x1A17, 0x1A1C, 0x1A55, 0x1A5F, 0x1A61,
    0x1A75, 0x1ABF, 0x1ACF, 0x1B00, 0x1B05, 0x1B35, 0x1B44, 0x1B80, 0x1B83,
    0x1BA1, 0x1BAE, 0x1BE7, 0x1BF2, 0x1C24, 0x1C37, 0x1DD3, 0x1DF5, 0x24B6,
    0x24EA, 0x2DE0, 0x2E00, 0xA674, 0xA67C, 0xA69E, 0xA6A0, 0xA802, 0xA803,
    0xA80B, 0xA80C, 0xA823, 0xA828, 0xA880, 0xA882, 0xA8B4, 0xA8C6, 0xA8FF,
    0xA900, 0xA926, 0xA92B, 0xA947, 0xA953, 0xA980, 0xA984, 0xA9B4, 0xA9C0,
    0xA9E5, 0xA9E6, 0xAA29, 0xAA37, 0xAA43, 0xAA44, 0xAA4C, 0xAA4E, 0xAA7B,
    0xAA7E, 0xAAB0, 0xAAB1, 0xAAB2, 0xAAB5, 0xAAB7, 0xAAB9, 0xAABE, 0xAABF,
    0xAAEB, 0xAAF0, 0xAAF5, 0xAAF6, 0xABE3, 0xABEB, 0xFB1E, 0xFB1F, 0x10376,
    0x1037B, 0x10A01, 0x10A04, 0x10A05, 0x10A07, 0x10A0C, 0x10A10, 0x10D24,
    0x10D28, 0x10D69, 0x10D6A, 0x10EAB, 0x10EAD, 0x10EFA, 0x10EFD, 0x11000,
    0x11003, 0x11038, 0x11046, 0x11073, 0x11075, 0x11080, 0x11083, 0x110B0,
    0x110C3, 0x11100, 0x11103, 0x11127, 0x11133, 0x11145, 0x11147, 0x11180,
    0x11183, 0x111B3, 0x111C0, 0x111CE, 0x111D0, 0x1122C, 0x1123F, 0x11241,
    0x11242, 0x112DF, 0x112E9, 0x11300, 0x11304, 0x1133E, 0x11345, 0x11347,
    0x11349, 0x1134B, 0x1134D, 0x11357, 0x11358, 0x11362, 0x11364, 0x113B8,
    0x113C1, 0x113C2, 0x113C3, 0x113C5, 0x113C6, 0x113C7, 0x113CB, 0x113CC,
    0x113CE, 0x11435, 0x11446, 0x114B0, 0x114C2, 0x115AF, 0x115B6, 0x115B8,
    0x115BF, 0x115DC, 0x115DE, 0x11630, 0x11641, 0x116AB, 0x116B6, 0x1171D,
    0x1172B, 0x1182C, 0x11839, 0x11930, 0x11936, 0x11937, 0x11939, 0x1193B,
    0x1193D, 0x11940, 0x11941, 0x11942, 0x11943, 0x119D1, 0x119D8, 0x119DA,
    0x119E0, 0x119E4, 0x119E5, 0x11A01, 0x11A0B, 0x11A35, 0x11A3A, 0x11A3B,
    0x11A3F, 0x11A51, 0x11A5C, 0x11A8A, 0x11A98, 0x11B60, 0x11B68, 0x11C2F,
    0x11C37, 0x11C38, 0x11C3F, 0x11C92, 0x11CA8, 0x11CA9, 0x11CB7, 0x11D31,
    0x11D37, 0x11D3A, 0x11D3B, 0x11D3C, 0x11D3E, 0x11D3F, 0x11D44, 0x11D47,
    0x11D48, 0x11D8A, 0x11D8F, 0x11D90, 0x11D92, 0x11D93, 0x11D97, 0x11EF3,
    0x11EF7, 0x11F00, 0x11F02, 0x11F03, 0x11F04, 0x11F34, 0x11F3B, 0x11F3E,
    0x11F41, 0x1611E, 0x1612F, 0x16F4F, 0x16F50, 0x16F51, 0x16F88, 0x16F8F,
    0x16F93, 0x16FF0, 0x16FF2, 0x1BC9E, 0x1BC9F, 0x1E000, 0x1E007, 0x1E008,
    0x1E019, 0x1E01B, 0x1E022, 0x1E023, 0x1E025, 0x1E026, 0x1E02B, 0x1E08F,
    0x1E090, 0x1E6E3, 0x1E6E4, 0x1E6E6, 0x1E6E7, 0x1E6EE, 0x1E6F0, 0x1E6F5,
    0x1E6F6, 0x1E947, 0x1E948, 0x1F130, 0x1F18A,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// A tokenizer file with the given header words and tokens.
    fn file(header: &[u32], tokens: &[&[u8]]) -> Vec<u8> {
        let mut words = [0u32; 256];
        words[..header.len()].copy_from_slice(header);
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for t in tokens {
            bytes.push(t.len() as u8);
            bytes.extend_from_slice(t);
        }
        bytes
    }

    const TOKENS: [&[u8]; 5] = [b"Once", b" upon", b" a", b"\xc3", b"\xa9<|endoftext|>"];

    #[test]
    fn decodes_tokens_and_joins_split_characters() {
        let tk = Tokenizer::parse(&file(&[20240328, 2, 5, 4], &TOKENS)).unwrap();
        assert_eq!((tk.len(), tk.eot), (5, 4));
        assert_eq!(tk.decode(&[0, 1, 2]), "Once upon a");
        assert_eq!(tk.decode(&[2, 3, 4]), " a\u{e9}<|endoftext|>");
        assert_eq!(tk.decode(&[3, 0]), "\u{fffd}Once");
    }

    /// The words of `text`.
    fn words(mut text: &str) -> Vec<&str> {
        let mut words = Vec::new();
        while !text.is_empty() {
            let (word, rest) = text.split_at(word_len(text));
            words.push(word);
            text = rest;
        }
        words
    }

    #[test]
    fn splits_words_as_gpt2s_pattern_does() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            (
                "don't we'll I'M",
                &["don", "'t", " we", "'ll", " I", "'", "M"],
            ),
            // A contraction ending needs no word before or after it.
            ("'send it's", &["'s", "end", " it", "'s"]),
            ("x!'s", &["x", "!'", "s"]),
            ("abc123 4.5", &["abc", "123", " 4", ".", "5"]),
            // Whitespace leaves its last character to the next word.
            ("a  b", &["a", " ", " b"]),
            ("a   \nb", &["a", "   ", "\n", "b"]),
            ("a\n\n b \t", &["a", "\n\n", " b", " \t"]),
            ("a \n", &["a", " \n"]),
            (" ?! x", &[" ?!", " x"]),
            ("  ", &["  "]),
            // A no-break space is whitespace, but only a space joins a word.
            (
                "a\u{a0}b \u{a0}c",
                &["a", "\u{a0}", "b", " ", "\u{a0}", "c"],
            ),
            (
                "na\u{ef}ve \u{65e5}\u{672c}1",
                &["na\u{ef}ve", " \u{65e5}\u{672c}", "1"],
            ),
            // Roman numeral eight is a number and one half too.
            ("x\u{2167}\u{bd}y", &["x", "\u{2167}\u{bd}", "y"]),
            // A Devanagari vowel sign and a circled letter are alphabetic
            // for Rust, but they are not letters.
            ("\u{939}\u{93f}\u{928}", &["\u{939}", "\u{93f}", "\u{928}"]),
            ("a\u{24b6}!b", &["a", "\u{24b6}!", "b"]),
            ("e\u{301}e", &["e", "\u{301}", "e"]),
        ];
        for (text, want) in cases {
            assert_eq!(words(text), *want, "{text:?}");
        }
    }

    #[test]
    fn splits_words_as_qwen2s_pattern_does() {
        // The words that tokenizers 0.23 gives with Qwen2's pattern.
        let cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            (
                "don't WE'LL I'M it'S",
                &["don", "'t", " WE", "'LL", " I", "'M", " it", "'S"],
            ),
            (
                "'send x'Re '\u{17f} '\u{17f}t",
                &["'s", "end", " x", "'Re", " '", "\u{17f}", " '", "\u{17f}t"],
            ),
            // Every number is a word of its own.
            ("abc123 4.5", &["abc", "1", "2", "3", " ", "4", ".", "5"]),
            ("a  b", &["a", " ", " b"]),
            ("a   \nb", &["a", "   \n", "b"]),
            ("a\n\n b \t", &["a", "\n\n", " b", " \t"]),
            ("a \n", &["a", " \n"]),
            (" ?! x", &[" ?!", " x"]),
            ("  ", &["  "]),
            // Any one character but a letter, number or line break may
            // start a run of letters.
            (" \tfoo", &[" ", "\tfoo"]),
            (
                "\tfoo (bar) [baz",
                &["\tfoo", " (", "bar", ")", " [", "baz"],
            ),
            ("...hello", &["...", "hello"]),
            ("a\u{a0}b \u{a0}c", &["a", "\u{a0}b", " ", "\u{a0}c"]),
            ("a\u{2028}b", &["a", "\u{2028}b"]),
            // Line breaks join the other characters or whitespace before
            // them.
            ("end!\n\n\nnext", &["end", "!\n\n\n", "next"]),
            ("  \n  x", &["  \n", " ", " x"]),
            ("x\r\n\r\ny", &["x", "\r\n\r\n", "y"]),
            ("x\u{2167}\u{bd}y", &["x", "\u{2167}", "\u{bd}", "y"]),
        ];
        for (text, want) in cases {
            let mut words = Vec::new();
            let mut rest = *text;
            while !rest.is_empty() {
                let (word, r) = rest.split_at(qwen2_word_len(rest));
                words.push(word);
                rest = r;
            }
            assert_eq!(words, *want, "{text:?}");
        }
    }

    #[test]
    fn the_marks_are_sorted_ranges_of_alphabetic_characters() {
        assert!(ALPHABETIC_MARKS.is_sorted_by(|a, b| a < b));
        for range in ALPHABETIC_MARKS.chunks(2) {
            for c in [range[0], range[1] - 1] {
                assert!(char::from_u32(c).unwrap().is_alphabetic(), "{c:#x}");
            }
        }
    }

    #[test]
    fn merges_the_pair_with_the_lowest_id_first() {
        // End-of-text is token 3. Tokens 4 to 7 are the merges, in order.
        let tokens: [&[u8]; 9] = [b"a", b"b", b"c", b"abc", b"bc", b"ab", b"abc", b" a", b" "];
        let tk = Tokenizer::parse(&file(&[20240328, 2, 9, 3], &tokens)).unwrap();
        let encoder = tk.encoder();
        // `bc` merges before `ab` and `a` with `bc` gives token 6, since
        // token 3 is not for text.
        assert_eq!(encoder.encode("abc").unwrap(), [6]);
        assert_eq!(encoder.encode("ab abcb").unwrap(), [5, 8, 6, 1]);
        assert_eq!(encoder.encode(" ac").unwrap(), [7, 2]);
        // Merges do not cross words.
        assert_eq!(encoder.encode("a  ab").unwrap(), [0, 8, 8, 5]);
        assert_eq!(encoder.encode("").unwrap(), []);
        assert_eq!(encoder.encode("abd"), Err('d'));
        assert_eq!(encoder.encode("ab \u{e9}c"), Err('\u{e9}'));
    }

    #[test]
    fn version_1_is_gpt2() {
        let tokens: Vec<Vec<u8>> = (0..50257)
            .map(|i: u32| i.to_string().into_bytes())
            .collect();
        let refs: Vec<&[u8]> = tokens.iter().map(|t| t.as_slice()).collect();
        let tk = Tokenizer::parse(&file(&[20240328, 1, 50257], &refs)).unwrap();
        assert_eq!(tk.eot, 50256);
        assert_eq!(tk.decode(&[12, 50256]), "1250256");
    }

    #[test]
    fn bad_files_are_rejected() {
        let error = |bytes: Vec<u8>| Tokenizer::parse(&bytes).unwrap_err();
        let cases = [
            (vec![0; 100], "too short for the header"),
            (file(&[1234, 2, 5, 4], &TOKENS), "magic 1234"),
            (file(&[20240328, 3, 5, 4], &TOKENS), "version 3"),
            (file(&[20240328, 1, 5], &TOKENS), "has 50257 tokens, not 5"),
            (file(&[20240328, 2, 5, 5], &TOKENS), "end-of-text token 5"),
            (
                file(&[20240328, 2, 6, 4], &TOKENS),
                "token 5 is empty or cut off",
            ),
            (file(&[20240328, 2, 2, 1], &[b"a", b""]), "token 1 is empty"),
            (file(&[20240328, 2, 4, 3], &TOKENS), "15 bytes follow"),
        ];
        for (bytes, want) in cases {
            let e = error(bytes);
            assert!(e.contains(want), "{e}");
        }
    }

    /// A `tokenizer.json` over the bytes of `ab c12\n`, with the
    /// pre-tokenizer `pre`. Its merges are not in the order of the ids:
    /// `bc` merges before `ab`.
    fn json(pre: &str) -> String {
        let digits = r#"{"type": "Digits", "individual_digits": true}"#;
        let bytes = r#"{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}"#;
        let pre = match pre {
            "bytes" => bytes.to_string(),
            "digits" => format!(r#"{{"type": "Sequence", "pretokenizers": [{digits}, {bytes}]}}"#),
            other => other.to_string(),
        };
        format!(
            r#"{{
  "version": "1.0",
  "added_tokens": [{{"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true}}],
  "normalizer": null,
  "pre_tokenizer": {pre},
  "post_processor": null,
  "decoder": {{"type": "ByteLevel"}},
  "model": {{
    "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
    "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {{"<|endoftext|>": 0, "a": 1, "b": 2, "c": 3, "\u0120": 4, "1": 5, "2": 6, "ab": 7,
              "bc": 8, "\u0120a": 9, "abc": 10, "12": 11, "\u010a": 12}},
    "merges": ["b c", "a b", "\u0120 a", ["a", "bc"], "1 2"]
  }}
}}"#
        )
    }

    #[test]
    fn a_tokenizer_json_encodes_by_its_merges() {
        let tk = Tokenizer::parse_json(json("bytes").as_bytes()).unwrap();
        assert_eq!((tk.len(), tk.eot), (13, 0));
        assert_eq!(tk.tokens[9], b" a");
        assert_eq!(tk.tokens[12], b"\n");
        let enc = tk.encoder();
        // `bc` is the earlier merge, though `ab` has the lower id.
        assert_eq!(enc.encode("abc"), Ok(vec![10]));
        assert_eq!(enc.encode("ab cb a\n"), Ok(vec![7, 4, 3, 2, 9, 12]));
        assert_eq!(enc.encode("12 a1"), Ok(vec![11, 9, 5]));
        // The text of an added token is that token and splits the words.
        assert_eq!(enc.encode("ab<|endoftext|>ab"), Ok(vec![7, 0, 7]));
        assert_eq!(enc.encode("<|endoftext|><|endoftext|>"), Ok(vec![0, 0]));
        assert_eq!(enc.encode("ab<|endoftext"), Err('<'));
        assert_eq!(enc.encode("a\u{e9}"), Err('\u{e9}'));
        assert_eq!(tk.decode(&[9, 0, 10, 12]), " a<|endoftext|>abc\n");
    }

    /// GPT-2's own file is older: its model has no type, its suffixes are
    /// empty strings and its pre-tokenizer does not say `use_regex`.
    #[test]
    fn an_older_tokenizer_json_reads_the_same() {
        let new = json("bytes");
        let mut old = new.clone();
        for (from, to) in [
            (r#""type": "BPE", "#, ""),
            (
                r#""end_of_word_suffix": null"#,
                r#""end_of_word_suffix": """#,
            ),
            (r#", "use_regex": true"#, ""),
            (
                r#""post_processor": null"#,
                r#""post_processor": {"type": "ByteLevel"}"#,
            ),
        ] {
            assert!(old.contains(from), "{from}");
            old = old.replacen(from, to, 1);
        }
        assert_eq!(
            Tokenizer::parse_json(old.as_bytes()),
            Tokenizer::parse_json(new.as_bytes())
        );
    }

    #[test]
    fn the_digits_pre_tokenizer_makes_each_digit_a_word() {
        let tk = Tokenizer::parse_json(json("digits").as_bytes()).unwrap();
        let enc = tk.encoder();
        assert_eq!(enc.encode("12"), Ok(vec![5, 6]));
        // The space before a digit is a word of its own.
        assert_eq!(enc.encode("ab 1 a2"), Ok(vec![7, 4, 5, 9, 6]));
    }

    /// Qwen2's tokenizer has an `NFC` normalizer, splits words by its own
    /// pattern and has more than 65,536 tokens.
    #[test]
    fn a_qwen2_tokenizer_json_normalizes_and_splits_by_its_pattern() {
        let pattern = QWEN2_PATTERN.replace('\\', "\\\\");
        let pre = format!(
            r#"{{"type": "Sequence", "pretokenizers": [
                {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated", "invert": false}},
                {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}}]}}"#
        );
        // The bytes of U+E9 and filler up to the added token 70000.
        let mut more = String::from(r#""\u00c3": 13, "\u00a9": 14"#);
        for i in 15..70_000 {
            more += &format!(r#", "x{i}": {i}"#);
        }
        let end = r#"im_end|>", "single_word": false, "lstrip": false, "rstrip": false"#;
        let text = json(&pre)
            .replacen(
                r#""normalizer": null"#,
                r#""normalizer": {"type": "NFC"}"#,
                1,
            )
            .replacen(r#""\u010a": 12"#, &format!(r#""\u010a": 12, {more}"#), 1)
            .replacen(
                r#""added_tokens": ["#,
                &format!(r#""added_tokens": [{{"id": 70000, "content": "<|{end}}}, "#),
                1,
            );
        let tk = Tokenizer::parse_json(text.as_bytes()).unwrap();
        assert_eq!((tk.len(), tk.eot), (70_001, 0));
        let enc = tk.encoder();
        assert_eq!(enc.encode("12"), Ok(vec![5, 6]));
        assert_eq!(enc.encode("ab 1\n"), Ok(vec![7, 4, 5, 12]));
        // e and a combining acute become U+E9, which has tokens.
        assert_eq!(enc.encode("e\u{301}"), Ok(vec![13, 14]));
        assert_eq!(enc.encode("ab<|im_end|>ab"), Ok(vec![7, 70_000, 7]));
        assert_eq!(tk.decode(&[70_000, 13, 14]), "<|im_end|>\u{e9}");
    }

    #[test]
    fn other_tokenizer_json_files_are_rejected() {
        let good = json("bytes");
        let cases = [
            (
                r#""normalizer": null"#,
                r#""normalizer": {"type": "NFKC"}"#,
                "the tokenizer has a normalizer other than `NFC`",
            ),
            (
                r#""add_prefix_space": false"#,
                r#""add_prefix_space": true"#,
                "the pre-tokenizer is not `ByteLevel`",
            ),
            (
                r#""use_regex": true"#,
                r#""use_regex": false"#,
                "the pre-tokenizer is not `ByteLevel`",
            ),
            (
                r#""type": "BPE""#,
                r#""type": "WordPiece""#,
                "the model is not `BPE`",
            ),
            (
                r#""end_of_word_suffix": null"#,
                r#""end_of_word_suffix": "</w>""#,
                "the model has `end_of_word_suffix`",
            ),
            (
                r#""byte_fallback": false"#,
                r#""byte_fallback": true"#,
                "the model has `byte_fallback`",
            ),
            (
                r#""content": "<|endoftext|>""#,
                r#""content": "<s>""#,
                "no added token `<|endoftext|>`",
            ),
            (
                r#""lstrip": false"#,
                r#""lstrip": true"#,
                "the added token \"<|endoftext|>\" is empty or has",
            ),
            (
                r#""a": 1"#,
                r#""\u2603": 1"#,
                "token \"\u{2603}\" is not written as byte-level characters",
            ),
            (
                r#""a": 1"#,
                r#""a": 13"#,
                "the id of token \"a\" is not below 13",
            ),
            (r#""a": 1"#, r#""a": 2"#, "two tokens have the id 2"),
            (
                r#""1 2"]"#,
                r#""1 c"]"#,
                "merge 4 is not two tokens that join to a token",
            ),
            (r#""version""#, r#"version"#, "bad JSON at byte"),
        ];
        for (from, to, want) in cases {
            assert!(good.contains(from), "{from}");
            let e = Tokenizer::parse_json(good.replacen(from, to, 1).as_bytes()).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        let joined = json(
            r#"{"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": false}, {"type": "ByteLevel"}]}"#,
        );
        let e = Tokenizer::parse_json(joined.as_bytes()).unwrap_err();
        assert!(e.contains("the pre-tokenizer is not `ByteLevel`"), "{e}");
    }

    #[test]
    fn bytes_are_written_as_gpt2_writes_them() {
        let chars = byte_chars();
        assert_eq!(chars.len(), 256);
        assert_eq!(
            [
                chars[&'A'],
                chars[&'\u{120}'],
                chars[&'\u{10a}'],
                chars[&'\u{e9}'],
                chars[&'\u{100}']
            ],
            [b'A', b' ', b'\n', 0xe9, 0]
        );
        // 0x7f to 0xa0 and 0xad do not print and come after the 33 below '!'.
        assert_eq!(
            [chars[&'\u{121}'], chars[&'\u{142}'], chars[&'\u{143}']],
            [0x7f, 0xa0, 0xad]
        );
    }
}
