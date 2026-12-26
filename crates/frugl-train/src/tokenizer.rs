//! Tokenizers for models trained on token files: llm.c's GPT-2 tokenizer
//! file, which turns token ids into text, a Hugging Face `tokenizer.json`
//! with a BPE model, byte-level or SentencePiece's, and the byte-pair
//! encoding that turns text into token ids.

use crate::json::Json;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;

/// The bytes of every token of a BPE vocabulary.
///
/// llm.c's `gpt2_tokenizer.bin` has no merge list. Encoding does not need
/// one, because GPT-2 numbers its tokens in merge order. A `tokenizer.json`
/// lists its merges and encoding follows them.
#[derive(Clone, PartialEq, Debug)]
pub struct Tokenizer {
    /// The bytes of token `i`.
    pub tokens: Vec<Vec<u8>>,
    /// The token that comes before every document: end-of-text for GPT-2
    /// and Qwen2, begin-of-text for Llama 3 and `<s>` for Llama 2.
    /// Sampling starts after it when the prompt gives no tokens.
    pub start: u32,
    /// The tokens that end a document, where sampling stops.
    pub stops: Vec<u32>,
    /// What a `tokenizer.json` gives besides the tokens.
    bpe: Option<Bpe>,
}

/// The encoding rules of a `tokenizer.json`.
#[derive(Clone, PartialEq, Debug)]
struct Bpe {
    /// For each pair of tokens that merge, the rank of the merge and the
    /// token it gives. The lowest rank merges first.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// The tokens that a word starts as, before any merge.
    alphabet: Alphabet,
    /// With `ignore_merges`, the id of each token of the vocabulary, by
    /// its text as a word holds it. A word that is a token is that token,
    /// without merges.
    whole: Option<HashMap<Vec<u8>, u32>>,
    normalizer: Normalizer,
    /// How the text is split into words.
    split: Split,
    /// The added tokens, such as `<|endoftext|>`, whose text in a string
    /// becomes the token. These match the text as written.
    raw: Added,
    /// The added tokens with `normalized`. They match the normalized text,
    /// by their own text normalized.
    normalized: Added,
    /// The ids of all added tokens.
    added_ids: HashSet<u32>,
    /// The ids of the added tokens marked `special`.
    special_ids: HashSet<u32>,
    /// The tokens that the post-processor puts before and after a text,
    /// or the type of a post-processor that frugl does not apply.
    around: Result<(Vec<u32>, Vec<u32>), String>,
}

/// Added tokens, found by their text. Gemma 3 has thousands.
#[derive(Clone, PartialEq, Debug)]
struct Added {
    /// The id of each token by its text. The first of two with one text
    /// is the one that matches.
    ids: HashMap<String, u32>,
    /// For each byte, the lengths of the texts that start with it, the
    /// longest first.
    lens: Vec<Vec<usize>>,
}

impl Added {
    fn new(list: Vec<(String, u32)>) -> Added {
        let mut lens = vec![Vec::new(); 256];
        let mut ids = HashMap::with_capacity(list.len());
        for (text, id) in list {
            let l: &mut Vec<usize> = &mut lens[text.as_bytes()[0] as usize];
            if !l.contains(&text.len()) {
                l.push(text.len());
            }
            ids.entry(text).or_insert(id);
        }
        for l in &mut lens {
            l.sort_by_key(|&n| Reverse(n));
        }
        Added { ids, lens }
    }

    /// The longest added token at the start of `text`: its length and id.
    fn at(&self, text: &str) -> Option<(usize, u32)> {
        let lens = &self.lens[*text.as_bytes().first()? as usize];
        lens.iter()
            .find_map(|&n| Some((n, *self.ids.get(text.get(..n)?)?)))
    }
}

/// The tokens that a word starts as.
#[derive(Clone, PartialEq, Debug)]
enum Alphabet {
    /// Byte-level BPE: one token per byte, from the token of each byte, for
    /// the bytes that have one.
    Bytes(Vec<Option<u32>>),
    /// SentencePiece's BPE: one token per character.
    Chars(Chars),
}

/// The characters of a SentencePiece vocabulary and how its decoder
/// writes tokens as text.
#[derive(Clone, PartialEq, Debug)]
struct Chars {
    /// The token of each character that is a token.
    chars: HashMap<char, u32>,
    /// With `byte_fallback`, the token `<0xXX>` of each byte. A character
    /// that is no token becomes the tokens of its UTF-8 bytes, if they all
    /// have one. Empty without `byte_fallback`.
    bytes: Vec<Option<u32>>,
    /// The unknown token, for any other character, and whether a run of
    /// such characters becomes one unknown token (`fuse_unk`).
    unk: Option<(u32, bool)>,
    /// Whether each token is a byte that the decoder joins with the bytes
    /// of the tokens next to it into UTF-8.
    byte: Vec<bool>,
    /// How many spaces the decoder strips from the start of a text: the
    /// space that encoding put before the text.
    strip: usize,
}

/// What the text goes through before it is split into words.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Normalizer {
    None,
    /// Unicode normalization form C.
    Nfc,
    /// SentencePiece's spaces: each space becomes `▁` and, with `prepend`,
    /// a `▁` goes before a text that is not empty.
    Spaces {
        prepend: bool,
    },
}

/// How the text is split into words.
#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) enum Split {
    /// GPT-2's pattern. With `digits` every number character is a word of
    /// its own first, as the `Digits` pre-tokenizer with
    /// `individual_digits` makes it.
    Gpt2 { digits: bool },
    /// Qwen2's pattern, which `qwen2_word_len` describes.
    Qwen2,
    /// Llama 3's pattern, Qwen2's with up to three numbers in a word.
    Llama3,
    /// Qwen2's pattern after a split at runs of up to three numbers, as in
    /// MiniCPM5. Unlike with Llama 3's, a word ends where a number starts.
    Groups,
    /// Qwen 3.5's pattern, Qwen2's with marks, such as accents, in the
    /// runs of letters.
    Qwen35,
    /// Muse Glimmer's pattern, which `cased_word_len` describes.
    Cased,
    /// Nemotron 3's pattern, Muse Glimmer's with one number in a word and
    /// without contractions.
    Nemotron3,
    /// Flint's three patterns, which `flint_words` describes.
    Flint,
    /// No pre-tokenizer: the text between two added tokens is one word.
    Whole,
    /// The `Metaspace` pre-tokenizer: each space becomes `▁`, `prepend`
    /// says when a `▁` goes before a text that does not start with one,
    /// and with `split` each `▁` after the start begins a word.
    Metaspace { prepend: Prepend, split: bool },
}

/// When `Metaspace` puts a `▁` before a text.
#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) enum Prepend {
    Always,
    /// Only before the text at the start of the string, not before the text
    /// after an added token.
    First,
    Never,
}

/// The pattern of the `Split` pre-tokenizer in Qwen2's `tokenizer.json`.
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pattern of the `Split` pre-tokenizer in Llama 3's `tokenizer.json`.
const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The patterns of the two `Split` pre-tokenizers in MiniCPM5's
/// `tokenizer.json`.
const GROUPS_PATTERNS: [&str; 2] = [
    r"\p{N}{1,3}",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// The pattern of the `Split` pre-tokenizer in Qwen 3.5's `tokenizer.json`.
pub(crate) const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pattern of the `Split` pre-tokenizer in Muse Glimmer's
/// `tokenizer.json`.
const CASED_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pattern of the `Split` pre-tokenizer in Nemotron 3's
/// `tokenizer.json`.
const NEMOTRON3_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The patterns of the three `Split` pre-tokenizers in Flint's `tokenizer.json`.
const FLINT_PATTERNS: [&str; 3] = [
    r"\p{N}{1,3}",
    "[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// SentencePiece's character for a space.
const SPACE: &str = "\u{2581}";

impl Tokenizer {
    /// Reads llm.c's `gpt2_tokenizer.bin` or a Hugging Face
    /// `tokenizer.json`, which starts with `{`. Next to a tokenizer.json,
    /// a `generation_config.json` may name more tokens that end a document
    /// with `eos_token_id`, as Qwen3's `<|im_end|>`. Sampling stops at them
    /// too, as transformers' `generate` does.
    pub fn read(path: &Path) -> Result<Tokenizer, String> {
        let err = |e: String| format!("{}: {e}", path.display());
        let bytes = std::fs::read(path).map_err(|e| {
            let of_model = path.file_name().is_some_and(|n| n == "tokenizer.json");
            err(match e.kind() == std::io::ErrorKind::NotFound && of_model {
                true => "No such file or directory. It is a file of the model. Copy it from the \
                         folder that `frugl download MODEL` prints"
                    .into(),
                false => crate::io_message(&e),
            })
        })?;
        let json = bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{');
        if !json {
            return Tokenizer::parse(&bytes).map_err(err);
        }
        let mut tk = Tokenizer::parse_json(&bytes).map_err(err)?;
        let config = path.with_file_name("generation_config.json");
        let err = |e: String| format!("{}: {e}", config.display());
        match std::fs::read(&config) {
            Ok(bytes) => tk.add_stops(&bytes).map_err(err)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(err(crate::io_message(&e))),
        }
        Ok(tk)
    }

    /// Adds the `eos_token_id` of a `generation_config.json`, one id or a
    /// list of them, to the tokens that end a document.
    fn add_stops(&mut self, config: &[u8]) -> Result<(), String> {
        let config = Json::parse(config)?;
        let ids = match config.get("eos_token_id") {
            None => return Ok(()),
            Some(Json::Arr(ids)) => &ids[..],
            Some(id) => std::slice::from_ref(id),
        };
        for id in ids {
            let id = (id.as_u64())
                .filter(|&id| id < self.len() as u64)
                .ok_or_else(|| {
                    format!(
                        "`eos_token_id` holds a value that is not a token of tokenizer.json, \
                         a whole number below {}",
                        self.len()
                    )
                })?;
            if !self.stops.contains(&(id as u32)) {
                self.stops.push(id as u32);
            }
        }
        Ok(())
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
        // Each token takes at least two bytes, so a bad count asks for no
        // more room than the file can fill.
        let mut tokens = Vec::with_capacity(n.min(rest.len() / 2));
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
            start: eot as u32,
            stops: vec![eot as u32],
            bpe: None,
        })
    }

    /// Parses a Hugging Face `tokenizer.json` with a BPE model of one of
    /// two kinds. Anything else is an error.
    ///
    /// Byte-level BPE, as GPT-2, SmolLM2, Qwen2 and Llama 3 have it: no
    /// normalizer or `NFC`, a pre-tokenizer and a `BPE` model with its
    /// vocabulary and merges. The pre-tokenizer is `ByteLevel` that splits
    /// words by GPT-2's pattern, maybe after a `Digits` pre-tokenizer that
    /// makes every digit a word, or the `Split` of Qwen2, Llama 3 or Muse Glimmer before
    /// a `ByteLevel` that does not split. A token of the vocabulary is
    /// written with one character for each byte: the byte's own character
    /// if it prints, or else a character from U+0100 on.
    ///
    /// SentencePiece's BPE, as Llama 2, Mistral and Gemma 3 have it: spaces
    /// become `▁`, either in a normalizer that may also put a `▁` before
    /// the text or in a `Metaspace` pre-tokenizer. After the normalizer,
    /// Gemma's `Split` at spaces finds none and changes nothing. A word
    /// starts as one token per character. With `byte_fallback`, a
    /// character that is no token becomes the tokens `<0x00>` to `<0xFF>`
    /// of its UTF-8 bytes. The decoder turns `▁` back into a space and
    /// joins the bytes of byte tokens, and its `Strip`, if it has one,
    /// takes the space that encoding put before a text off the start of
    /// the decoded text.
    ///
    /// An added token is its text. A document starts with the added token
    /// `<|endoftext|>` and ends with it. Llama 3 has no such token: a
    /// document starts with `<|begin_of_text|>` and ends with
    /// `<|end_of_text|>`, `<|eom_id|>` or `<|eot_id|>`. Llama 2's starts
    /// with `<s>` and ends with `</s>`. Gemma's starts with `<bos>` and
    /// ends with `<eos>` or `<end_of_turn>`, and its `<s>` is HTML's. The
    /// post-processor may put tokens around a prompt: `ByteLevel` puts
    /// none and `TemplateProcessing` puts the special tokens of its
    /// `single` template, also inside a `Sequence`.
    pub fn parse_json(text: &[u8]) -> Result<Tokenizer, String> {
        let unsupported = |what: &str| {
            format!(
                "{what}: frugl reads a tokenizer.json with a byte-level BPE model, as GPT-2's, \
                 Qwen2's or Llama 3's, or with SentencePiece's BPE, \
                 as Llama 2's, Mistral's or Gemma 3's"
            )
        };
        let root = Json::parse(text)?;
        let kind = |v: &Json| v.get("type").and_then(Json::as_str).map(str::to_string);
        let is = |v: &Json, name: &str, want: bool| match v.get(name) {
            Some(Json::Bool(b)) => *b == want,
            None => true,
            Some(_) => false,
        };
        let flag = |v: &Json, name: &str| match v.get(name) {
            None => Ok(false),
            Some(Json::Bool(b)) => Ok(*b),
            Some(_) => Err(format!("bad tokenizer.json: `{name}` is not true or false")),
        };
        let string = |v: &Json, name: &str| v.get(name).and_then(Json::as_str).map(str::to_string);
        // A `Replace` of the string `from` by `to`.
        let replace = |p: &Json, from: &str, to: &str| {
            kind(p).as_deref() == Some("Replace")
                && p.get("pattern")
                    .and_then(|p| p.get("String"))
                    .and_then(Json::as_str)
                    == Some(from)
                && string(p, "content").as_deref() == Some(to)
        };
        let normalizer = match steps(root.get("normalizer"), "normalizers")?[..] {
            [] => Normalizer::None,
            [n] if kind(n).as_deref() == Some("NFC") => Normalizer::Nfc,
            [r] if replace(r, " ", SPACE) => Normalizer::Spaces { prepend: false },
            [p, r]
                if kind(p).as_deref() == Some("Prepend")
                    && string(p, "prepend").as_deref() == Some(SPACE)
                    && replace(r, " ", SPACE) =>
            {
                Normalizer::Spaces { prepend: true }
            }
            _ => {
                return Err(unsupported(
                    "the normalizer is not `NFC`, or SentencePiece's `Replace` of spaces by `▁`, \
                     maybe after a `Prepend` of `▁`",
                ));
            }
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
        // The pattern of a `Split` pre-tokenizer that keeps every character.
        let regex = |p: &Json| {
            // Both keep the words. The patterns match every character, so
            // `Removed` with `invert` finds nothing to remove.
            let whole = match p.get("behavior").and_then(Json::as_str) {
                Some("Isolated") => is(p, "invert", false),
                Some("Removed") => p.get("invert") == Some(&Json::Bool(true)),
                _ => false,
            };
            if kind(p).as_deref() != Some("Split") || !whole {
                return None;
            }
            p.get("pattern")
                .and_then(|r| r.get("Regex"))
                .and_then(Json::as_str)
                .map(str::to_string)
        };
        let are = |splits: &[&Json], patterns: &[&str]| {
            let same = |(s, p): (&&Json, &&str)| regex(s).as_deref() == Some(*p);
            splits.iter().zip(patterns).all(same)
        };
        // The split of one with a pattern frugl knows.
        let pattern = |p: &Json| match regex(p)?.as_str() {
            QWEN2_PATTERN => Some(Split::Qwen2),
            LLAMA3_PATTERN => Some(Split::Llama3),
            QWEN35_PATTERN => Some(Split::Qwen35),
            CASED_PATTERN => Some(Split::Cased),
            NEMOTRON3_PATTERN => Some(Split::Nemotron3),
            _ => None,
        };
        // A `Split` at the string " ", which splits nothing once the
        // normalizer has turned every space into `▁`.
        let spaces = |p: &Json| {
            kind(p).as_deref() == Some("Split")
                && p.get("pattern")
                    .and_then(|p| p.get("String"))
                    .and_then(Json::as_str)
                    == Some(" ")
                && is(p, "invert", false)
                && matches!(normalizer, Normalizer::Spaces { .. })
        };
        let pre = steps(root.get("pre_tokenizer"), "pretokenizers")?;
        let split = match pre[..] {
            [p] if byte_level(p, true) => Split::Gpt2 { digits: false },
            [d, p] if digit(d) && byte_level(p, true) => Split::Gpt2 { digits: true },
            [q, p] if byte_level(p, false) && pattern(q).is_some() => pattern(q).unwrap(),
            [n, q, p] if byte_level(p, false) && are(&[n, q], &GROUPS_PATTERNS) => Split::Groups,
            [n, h, q, p] if byte_level(p, false) && are(&[n, h, q], &FLINT_PATTERNS) => {
                Split::Flint
            }
            [] => Split::Whole,
            [p] if spaces(p) => Split::Whole,
            [p] if kind(p).as_deref() == Some("Metaspace") => metaspace(p)?,
            _ => {
                return Err(unsupported(
                    "the pre-tokenizer is not `ByteLevel` without a prefix space, \
                     alone or after `Digits` with `individual_digits`, \
                     the `Split` of Qwen2, Llama 3, MiniCPM5 or Flint before `ByteLevel`, `Metaspace`, \
                     or a `Split` at spaces after SentencePiece's normalizer",
                ));
            }
        };
        // SentencePiece turns spaces into `▁` once, in the normalizer or in
        // the pre-tokenizer. Byte-level BPE reads the text as it is or in
        // NFC.
        let sentencepiece = match (split, normalizer) {
            (Split::Whole, Normalizer::Spaces { .. })
            | (Split::Metaspace { .. }, Normalizer::None) => true,
            (Split::Whole, _) => {
                return Err(unsupported(
                    "the tokenizer has no pre-tokenizer and no normalizer that turns spaces into `▁`",
                ));
            }
            (Split::Metaspace { .. }, _) => {
                return Err(unsupported("`Metaspace` comes after a normalizer"));
            }
            (_, Normalizer::Spaces { .. }) => {
                return Err(unsupported(
                    "SentencePiece's normalizer comes before a byte-level pre-tokenizer",
                ));
            }
            _ => false,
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
        let byte_fallback = flag(model, "byte_fallback")?;
        if byte_fallback && !sentencepiece {
            return Err(unsupported("a byte-level model has `byte_fallback`"));
        }
        let ignore_merges = flag(model, "ignore_merges")?;
        let Some(Json::Obj(vocab)) = model.get("vocab") else {
            return Err("bad tokenizer.json: the model has no `vocab` object".into());
        };

        // The text and id of every token: the vocabulary, then the added
        // tokens, which may repeat entries of the vocabulary.
        let (mut added, mut special_ids) = (Vec::new(), HashSet::new());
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
                added.push((text.to_string(), id, flag(a, "normalized")?));
                if flag(a, "special")? {
                    special_ids.insert(id as u32);
                }
            }
        }
        // Every id below the largest has a token, so an id is below the
        // number of tokens. A larger one would ask for room for them all.
        let most = vocab.len() + added.len();
        if let Some((text, ..)) = added.iter().find(|a| a.1 >= most as u64) {
            return Err(format!(
                "bad tokenizer.json: the id of the added token {text:?} is not below {most}"
            ));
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
        let mut byte = vec![false; if sentencepiece { n } else { 0 }];
        let added_ids: HashSet<u32> = added.iter().map(|a| a.1 as u32).collect();
        for (text, id) in vocab {
            let id = id.as_u64().filter(|&id| id < n as u64);
            let id = id.ok_or_else(|| {
                format!("bad tokenizer.json: the id of token {text:?} is not below {n}")
            })? as usize;
            // The text of an added token comes from its entry below. As a
            // token of the vocabulary it can still be part of a merge, as
            // Gemma's runs of line breaks are.
            if added_ids.contains(&(id as u32)) {
                ids.insert(text.as_str(), id as u32);
                continue;
            }
            let bytes: Option<Vec<u8>> = match sentencepiece {
                true => match byte_token(text) {
                    Some(b) => {
                        byte[id] = true;
                        Some(vec![b])
                    }
                    None => Some(text.replace(SPACE, " ").into_bytes()),
                },
                false => text.chars().map(|c| unmap.get(&c).copied()).collect(),
            };
            let bytes = bytes
                .filter(|b| !b.is_empty())
                .ok_or_else(|| match sentencepiece {
                    true => "bad tokenizer.json: a token of the vocabulary is empty".to_string(),
                    false => unsupported(&format!(
                        "token {text:?} is not written as byte-level characters"
                    )),
                })?;
            if tokens[id].replace(bytes).is_some() {
                return Err(format!("bad tokenizer.json: two tokens have the id {id}"));
            }
            ids.insert(text.as_str(), id as u32);
        }
        // tokenizers writes an added token with `normalized` as its text
        // normalized, so Llama 2's `</s>` decodes with the space of its `▁`.
        for (text, id, norm) in &added {
            let mut text = match norm {
                true => normalizer.apply(text).into_owned(),
                false => text.clone(),
            };
            if sentencepiece {
                text = text.replace(SPACE, " ");
            }
            tokens[*id as usize] = Some(text.into_bytes());
        }
        let tokens: Vec<Vec<u8>> = match tokens.iter().position(Option::is_none) {
            Some(i) => return Err(format!("bad tokenizer.json: no token has the id {i}")),
            None => tokens.into_iter().flatten().collect(),
        };
        let added_id = |text: &str| added.iter().find(|a| a.0 == text).map(|a| a.1 as u32);
        let (start, stops) = if let Some(eot) = added_id("<|endoftext|>") {
            (eot, vec![eot])
        } else if let (Some(start), Some(end)) =
            (added_id("<|begin_of_text|>"), added_id("<|end_of_text|>"))
        {
            let ends = ["<|eom_id|>", "<|eot_id|>"].map(added_id);
            let ends = ends.into_iter().flatten();
            (start, [end].into_iter().chain(ends).collect())
        } else if let (Some(start), Some(end)) = (added_id("<bos>"), added_id("<eos>")) {
            // Gemma's added tokens also hold HTML's `<s>` and `</s>`.
            let turns = ["<end_of_turn>", "<turn|>"].map(added_id);
            let turns = turns.into_iter().flatten();
            (start, [end].into_iter().chain(turns).collect())
        } else if let (Some(start), Some(end)) = (added_id("<s>"), added_id("</s>")) {
            (start, vec![end])
        } else if let Some(eot) = added_id("<|end_of_text|>") {
            // Granite's, which both starts and ends a document.
            (eot, vec![eot])
        } else {
            return Err(unsupported(
                "no added token `<|endoftext|>`, `<|end_of_text|>`, `<|begin_of_text|>` and `<|end_of_text|>`, \
                 `<s>` and `</s>`, or `<bos>` and `<eos>`",
            ));
        };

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
        let around = post_processor(root.get("post_processor"), tokens.len());
        let alphabet = match sentencepiece {
            false => {
                let mut bytes = vec![None; 256];
                for (c, b) in &unmap {
                    bytes[*b as usize] = ids.get(&*c.encode_utf8(&mut [0; 4])).copied();
                }
                Alphabet::Bytes(bytes)
            }
            true => {
                let one = |t: &str| {
                    let mut c = t.chars();
                    c.next().filter(|_| c.next().is_none())
                };
                let chars = ids.iter().filter_map(|(t, &id)| Some((one(t)?, id)));
                let bytes = match byte_fallback {
                    true => (0..=255u8)
                        .map(|b| ids.get(format!("<0x{b:02X}>").as_str()).copied())
                        .collect(),
                    false => Vec::new(),
                };
                // The unknown token is often an added token too, so it is
                // looked for in the whole vocabulary.
                let unk = match model.get("unk_token") {
                    None => None,
                    Some(Json::Str(u)) => {
                        let id = vocab.iter().find(|v| v.0 == *u).and_then(|v| v.1.as_u64());
                        let id = id.ok_or_else(|| {
                            format!("bad tokenizer.json: the unknown token {u:?} is not in the vocabulary")
                        })?;
                        Some((id as u32, flag(model, "fuse_unk")?))
                    }
                    Some(_) => {
                        return Err("bad tokenizer.json: `unk_token` is not a string".into());
                    }
                };
                Alphabet::Chars(Chars {
                    chars: chars.collect(),
                    bytes,
                    unk,
                    byte,
                    strip: decoder_strip(root.get("decoder")).map_err(|e| unsupported(&e))?,
                })
            }
        };
        // A byte-level word holds the bytes of the text and a SentencePiece
        // word the characters of the vocabulary.
        let whole = ignore_merges.then(|| {
            let key = |text: &str, id: u32| match sentencepiece {
                true => text.as_bytes().to_vec(),
                false => tokens[id as usize].clone(),
            };
            ids.iter().map(|(text, &id)| (key(text, id), id)).collect()
        });
        // The longest added token that starts at a position is the match.
        // A normalized one matches by its own text normalized.
        let (mut raw, mut normalized) = (Vec::new(), Vec::new());
        for (text, id, norm) in added {
            match norm {
                true => normalized.push((normalizer.apply(&text).into_owned(), id as u32)),
                false => raw.push((text, id as u32)),
            }
        }
        Ok(Tokenizer {
            tokens,
            start,
            stops,
            bpe: Some(Bpe {
                merges,
                alphabet,
                whole,
                normalizer,
                split,
                raw: Added::new(raw),
                normalized: Added::new(normalized),
                added_ids,
                special_ids,
                around,
            }),
        })
    }

    /// What a byte-level BPE `tokenizer.json` gives, for writing it in
    /// another format. `None` for llm.c's file and SentencePiece's BPE.
    pub(crate) fn byte_level(&self) -> Option<ByteLevel<'_>> {
        let bpe = self.bpe.as_ref()?;
        if !matches!(bpe.alphabet, Alphabet::Bytes(_)) {
            return None;
        }
        let mut merges: Vec<_> = bpe
            .merges
            .iter()
            .map(|(&p, &(rank, _))| (rank, p))
            .collect();
        merges.sort_unstable();
        let mut chars = ['\0'; 256];
        for (c, b) in byte_chars() {
            chars[b as usize] = c;
        }
        let texts = (self.tokens.iter().enumerate())
            .map(|(id, t)| match bpe.added_ids.contains(&(id as u32)) {
                true => String::from_utf8_lossy(t).into_owned(),
                false => t.iter().map(|&b| chars[b as usize]).collect(),
            })
            .collect();
        Some(ByteLevel {
            split: bpe.split,
            texts,
            merges: merges.into_iter().map(|m| m.1).collect(),
            added: &bpe.added_ids,
            special: &bpe.special_ids,
        })
    }

    /// What a `tokenizer.json` of SentencePiece's BPE gives, for writing it
    /// in another format. `None` for any other tokenizer and for one that
    /// does more to a text than write `▁` for each space, as Llama 2's does.
    pub(crate) fn pieces(&self) -> Option<Pieces<'_>> {
        let bpe = self.bpe.as_ref()?;
        let Alphabet::Chars(chars) = &bpe.alphabet else {
            return None;
        };
        if bpe.normalizer != (Normalizer::Spaces { prepend: false })
            || bpe.split != Split::Whole
            || bpe.whole.is_some()
            || chars.bytes.len() != 256
            || chars.bytes.contains(&None)
        {
            return None;
        }
        let texts = (self.tokens.iter().enumerate())
            .map(|(id, t)| match chars.byte.get(id) {
                Some(true) => format!("<0x{:02X}>", t[0]),
                _ => {
                    let text = String::from_utf8_lossy(t);
                    match bpe.added_ids.contains(&(id as u32)) {
                        true => text.into_owned(),
                        false => text.replace(' ', SPACE),
                    }
                }
            })
            .collect();
        let mut merged: Vec<_> = bpe.merges.values().copied().collect();
        merged.sort_unstable();
        Some(Pieces {
            texts,
            byte: &chars.byte,
            merged: merged.into_iter().map(|m| m.1).collect(),
            added: &bpe.added_ids,
            special: &bpe.special_ids,
        })
    }

    /// The tokens that the post-processor of a `tokenizer.json` puts before
    /// and after a text. `None` if frugl does not apply it and for llm.c's
    /// file.
    pub fn around(&self) -> Option<&(Vec<u32>, Vec<u32>)> {
        self.bpe.as_ref()?.around.as_ref().ok()
    }

    /// The tokens that sampling continues after the text `prompt`. For a
    /// `tokenizer.json` they are the ones `tokenizer(prompt)` gives in
    /// transformers, with the tokens of the post-processor. For llm.c's
    /// file, or a post-processor that frugl does not apply, the start
    /// token comes first, as in llm.c. Without tokens the start token
    /// is the prompt.
    ///
    /// Fails with the first character that has a byte without a token.
    pub fn prompt(&self, prompt: &str) -> Result<Vec<u32>, char> {
        let tokens = self.encoder().encode(prompt)?;
        let mut out = match self.bpe.as_ref().map(|b| &b.around) {
            Some(Ok((before, after))) => [&before[..], &tokens, after].concat(),
            _ => [vec![self.start], tokens].concat(),
        };
        if out.is_empty() {
            out.push(self.start);
        }
        Ok(out)
    }

    /// The type of the `tokenizer.json` post-processor that frugl does
    /// not apply to a prompt, if there is one.
    pub fn unknown_post_processor(&self) -> Option<&str> {
        self.bpe.as_ref()?.around.as_ref().err().map(String::as_str)
    }

    /// A tokenizer without merges whose last token is `end`.
    #[cfg(test)]
    pub(crate) fn of_tokens(tokens: Vec<Vec<u8>>, end: u32) -> Tokenizer {
        Tokenizer {
            tokens,
            start: end,
            stops: vec![end],
            bpe: None,
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// The id of the added token `text` of a `tokenizer.json`, such as
    /// `<|im_end|>`.
    pub fn added(&self, text: &str) -> Option<u32> {
        let bpe = self.bpe.as_ref()?;
        let normalized = bpe.normalizer.apply(text);
        let raw = bpe.raw.ids.get(text);
        raw.or_else(|| bpe.normalized.ids.get(&*normalized))
            .copied()
    }

    /// Whether token `k` is not text: one marked `special` or one that
    /// starts or ends a document.
    pub fn is_special(&self, k: u32) -> bool {
        let marked = self
            .bpe
            .as_ref()
            .is_some_and(|b| b.special_ids.contains(&k));
        marked || k == self.start || self.stops.contains(&k)
    }

    /// `text` with a space after the first character of each special token
    /// in it, such as `< |im_end|>`, so that all of it is read as text. The
    /// tokens `control` count as special too. Other text stays as it is.
    pub(crate) fn plain(&self, text: &str, control: &[&str]) -> String {
        let Some(bpe) = &self.bpe else {
            return text.to_string();
        };
        let control: Vec<u32> = control.iter().filter_map(|c| self.added(c)).collect();
        let special = |id: &u32| self.is_special(*id) || control.contains(id);
        // Most text has none, which one pass over it shows. A template may
        // write a space before the text.
        let none = |text: &str| {
            let mut added = Vec::new();
            let done = for_pieces(bpe, text, &mut added, |_, _, _| Ok(()));
            done.is_ok() && !added.iter().any(special)
        };
        if none(text) && none(&format!(" {text}")) {
            return text.to_string();
        }
        let special =
            |added: &Added, rest: &str| (added.at(rest)).is_some_and(|(_, id)| special(&id));
        // A normalized token matches the normalized text. With Llama 2's
        // normalizer `</s>` is `▁</s>` there, so the start of the rest that
        // can hold a token is normalized too. A character of n bytes is
        // composed of fewer than 2 n.
        let longest = bpe.normalized.lens.iter().flatten().max();
        let normal = |rest: &str| {
            longest.is_some_and(|&n| {
                let end = rest.char_indices().nth(2 * n).map_or(rest.len(), |c| c.0);
                special(&bpe.normalized, &bpe.normalizer.apply(&rest[..end]))
            })
        };
        let mut out = String::with_capacity(text.len());
        for (i, c) in text.char_indices() {
            out.push(c);
            let rest = &text[i..];
            if special(&bpe.raw, rest) || normal(rest) {
                out.push(' ');
            }
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The text of `tokens`. A character can span tokens, so the bytes are
    /// joined before they are read as UTF-8. Bytes that do not form
    /// UTF-8 become U+FFFD.
    ///
    /// SentencePiece's decoder joins only the bytes of byte tokens next
    /// to each other, and a run of them that is not UTF-8 becomes one
    /// U+FFFD per byte. Its `▁` is a space, which the text keeps: see
    /// [`Tokenizer::decode_after`].
    pub fn decode(&self, tokens: &[u32]) -> String {
        let byte = match self.bpe.as_ref().map(|b| &b.alphabet) {
            Some(Alphabet::Chars(c)) => &c.byte[..],
            _ => &[],
        };
        if byte.is_empty() {
            let bytes: Vec<u8> = tokens
                .iter()
                .flat_map(|&t| &self.tokens[t as usize])
                .copied()
                .collect();
            return String::from_utf8_lossy(&bytes).into_owned();
        }
        let mut text = String::new();
        let mut run = Vec::new();
        let flush = |text: &mut String, run: &mut Vec<u8>| {
            match std::str::from_utf8(run) {
                Ok(s) => text.push_str(s),
                Err(_) => text.extend(std::iter::repeat_n('\u{fffd}', run.len())),
            }
            run.clear();
        };
        for &t in tokens {
            let bytes = &self.tokens[t as usize];
            if byte[t as usize] {
                run.extend_from_slice(bytes);
                continue;
            }
            flush(&mut text, &mut run);
            text.push_str(&String::from_utf8_lossy(bytes));
        }
        flush(&mut text, &mut run);
        text
    }

    /// The text of `tokens` that follow the tokens `before`, as `decode`
    /// gives it. SentencePiece puts a `▁` before a text, and its decoder
    /// strips the space from the start of the decoded text. So the tokens
    /// after nothing or only added tokens, such as `<s>`, lose the spaces
    /// at their start, up to as many as the decoder strips. Tokens after
    /// text keep them, since they continue it.
    pub fn decode_after(&self, before: &[u32], tokens: &[u32]) -> String {
        let mut text = self.decode(tokens);
        if let Some(bpe) = &self.bpe
            && let Alphabet::Chars(c) = &bpe.alphabet
            && before.iter().all(|t| bpe.added_ids.contains(t))
        {
            let spaces = text
                .bytes()
                .take(c.strip)
                .take_while(|&b| b == b' ')
                .count();
            text.drain(..spaces);
        }
        text
    }

    /// An encoder that turns text into the tokens of this vocabulary.
    pub fn encoder(&self) -> Encoder<'_> {
        let mut ids = HashMap::new();
        if self.bpe.is_none() {
            ids.reserve(self.tokens.len());
            for (i, t) in self.tokens.iter().enumerate() {
                if i != self.start as usize {
                    ids.entry(t.as_slice()).or_insert(i as u32);
                }
            }
        }
        Encoder { tokens: self, ids }
    }
}

/// The facts of a byte-level BPE `tokenizer.json`.
pub(crate) struct ByteLevel<'a> {
    /// How the text is split into words.
    pub split: Split,
    /// The text of each token as the vocabulary writes it: an added token
    /// as itself and any other in GPT-2's characters for bytes.
    pub texts: Vec<String>,
    /// The pairs of tokens that merge, the first merge first.
    pub merges: Vec<(u32, u32)>,
    /// The added tokens, and those of them marked `special`.
    pub added: &'a HashSet<u32>,
    pub special: &'a HashSet<u32>,
}

/// The parts of a SentencePiece BPE that [`Tokenizer::pieces`] gives.
pub(crate) struct Pieces<'a> {
    /// The text of each token, with `▁` for a space and `<0xXX>` for a byte.
    /// That of an added token is as it stands in a text.
    pub texts: Vec<String>,
    /// Whether each token is one of a byte.
    pub byte: &'a [bool],
    /// The token that each merge gives, the lowest rank first.
    pub merged: Vec<u32>,
    /// The ids of the added tokens.
    pub added: &'a HashSet<u32>,
    /// The ids of the added tokens marked `special`.
    pub special: &'a HashSet<u32>,
}

/// The `Metaspace` pre-tokenizer `p`. Older files say `add_prefix_space`
/// instead of `prepend_scheme`, and tokenizers refuses a file where the two
/// disagree. Without `split`, `Metaspace` splits.
fn metaspace(p: &Json) -> Result<Split, String> {
    if p.get("replacement").and_then(Json::as_str) != Some(SPACE) {
        return Err(format!(
            "the `Metaspace` replacement is not `{SPACE}`: frugl reads SentencePiece's"
        ));
    }
    let prepend = match p.get("prepend_scheme").map(Json::as_str) {
        None => Prepend::Always,
        Some(Some("always")) => Prepend::Always,
        Some(Some("first")) => Prepend::First,
        Some(Some("never")) => Prepend::Never,
        Some(_) => {
            return Err(
                "bad tokenizer.json: `prepend_scheme` is not `always`, `first` or `never`".into(),
            );
        }
    };
    match p.get("add_prefix_space") {
        None => {}
        Some(Json::Bool(b)) if *b == (prepend != Prepend::Never) => {}
        Some(_) => {
            return Err(
                "bad tokenizer.json: `add_prefix_space` does not match `prepend_scheme`".into(),
            );
        }
    }
    let split = match p.get("split") {
        None => true,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err("bad tokenizer.json: `split` is not true or false".into()),
    };
    Ok(Split::Metaspace { prepend, split })
}

/// How many spaces the SentencePiece decoder `d` strips from the start of
/// a text. It must turn `▁` into a space, read byte tokens as bytes and
/// fuse the tokens, as the decoders of Llama 2 and Mistral do, and may
/// then strip spaces from the start.
fn decoder_strip(d: Option<&Json>) -> Result<usize, String> {
    let is = |v: &Json, kind: &str| v.get("type").and_then(Json::as_str) == Some(kind);
    let text = |v: &Json, name: &str| v.get(name).and_then(Json::as_str).map(str::to_string);
    let replace = |p: &Json| {
        is(p, "Replace")
            && p.get("pattern").and_then(|p| text(p, "String")).as_deref() == Some(SPACE)
            && text(p, "content").as_deref() == Some(" ")
    };
    let strip = |p: &Json| {
        let n = |name: &str| p.get(name).and_then(Json::as_u64);
        let spaces = is(p, "Strip") && text(p, "content").as_deref() == Some(" ");
        n("start").filter(|_| spaces && n("stop") == Some(0))
    };
    match steps(d, "decoders")?[..] {
        [r, b, f, ref rest @ ..] if replace(r) && is(b, "ByteFallback") && is(f, "Fuse") => {
            match rest {
                [] => Ok(0),
                [s] if strip(s).is_some() => Ok(strip(s).unwrap() as usize),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
    .map_err(|()| {
        format!(
            "the decoder is not SentencePiece's: a `Replace` of `{SPACE}` by a space, \
             `ByteFallback` and `Fuse`, maybe before a `Strip` of spaces at the start"
        )
    })
}

/// The steps of `v`: the list `list` of a `Sequence`, or `v` itself.
fn steps<'a>(v: Option<&'a Json>, list: &str) -> Result<Vec<&'a Json>, String> {
    match v {
        None => Ok(Vec::new()),
        Some(p) if p.get("type").and_then(Json::as_str) == Some("Sequence") => match p.get(list) {
            Some(Json::Arr(steps)) => Ok(steps.iter().collect()),
            _ => Err(format!("bad tokenizer.json: `{list}` is not an array")),
        },
        Some(p) => Ok(vec![p]),
    }
}

/// The byte of a token that the `ByteFallback` decoder reads as a byte:
/// `<0x`, two hex digits and `>`, as tokenizers reads them.
fn byte_token(text: &str) -> Option<u8> {
    if text.len() != 6 {
        return None;
    }
    u8::from_str_radix(text.strip_prefix("<0x")?.strip_suffix('>')?, 16).ok()
}

impl Prepend {
    /// The text that `Metaspace` makes of `text`, which starts at byte
    /// `at` of the string: each space a `▁`, after a `▁` if the scheme puts
    /// one there and the text does not start with a space.
    fn apply(self, text: &str, at: usize) -> String {
        let first = match self {
            Prepend::Always => true,
            Prepend::First => at == 0,
            Prepend::Never => false,
        };
        let mut s = String::with_capacity(text.len() + 3);
        if first && !text.starts_with([' ', '\u{2581}']) {
            s.push_str(SPACE);
        }
        s + &text.replace(' ', SPACE)
    }
}

impl Normalizer {
    fn apply(self, text: &str) -> Cow<'_, str> {
        match self {
            Normalizer::None => Cow::Borrowed(text),
            Normalizer::Nfc => crate::nfc::nfc(text),
            Normalizer::Spaces { prepend } => {
                let mut s = String::with_capacity(text.len() + 3);
                if prepend && !text.is_empty() {
                    s.push_str(SPACE);
                }
                Cow::Owned(s + &text.replace(' ', SPACE))
            }
        }
    }
}

/// The most tokens that a `TemplateProcessing` puts around a text. Models
/// have one or two.
const MOST_AROUND: usize = 1024;

/// The tokens that the post-processor `p` of a `tokenizer.json` puts
/// before and after a single text, or its type if frugl does not know it.
/// The tokens are below `n`.
fn post_processor(p: Option<&Json>, n: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
    let Some(p) = p else {
        return Ok((Vec::new(), Vec::new()));
    };
    let kind = p.get("type").and_then(Json::as_str).unwrap_or("no type");
    let unknown = || kind.to_string();
    match kind {
        "ByteLevel" => Ok((Vec::new(), Vec::new())),
        "Sequence" => {
            let Some(Json::Arr(list)) = p.get("processors") else {
                return Err(unknown());
            };
            // Each processor puts its tokens around what the ones before
            // it give.
            let (mut before, mut after) = (Vec::new(), Vec::new());
            for q in list {
                let (b, a) = post_processor(Some(q), n)?;
                before.splice(0..0, b);
                after.extend(a);
            }
            Ok((before, after))
        }
        "TemplateProcessing" => {
            let Some(Json::Arr(items)) = p.get("single") else {
                return Err(unknown());
            };
            let (mut before, mut after, mut text) = (Vec::new(), Vec::new(), false);
            for item in items {
                if item.get("Sequence").is_some() {
                    if text {
                        return Err(unknown());
                    }
                    text = true;
                    continue;
                }
                let name = item.get("SpecialToken").and_then(|t| t.get("id"));
                let name = name.and_then(Json::as_str).ok_or_else(unknown)?;
                let ids = p.get("special_tokens").and_then(|t| t.get(name));
                let Some(Json::Arr(ids)) = ids.and_then(|t| t.get("ids")) else {
                    return Err(unknown());
                };
                // A token of a few bytes can stand for a long list, so a
                // small file could ask for more than fits in memory.
                if before.len() + after.len() + ids.len() > MOST_AROUND {
                    return Err(format!("{kind} with more than {MOST_AROUND} tokens"));
                }
                for id in ids {
                    let id = id.as_u64().filter(|&id| id < n as u64);
                    let id = id.ok_or_else(unknown)? as u32;
                    match text {
                        false => before.push(id),
                        true => after.push(id),
                    }
                }
            }
            match text {
                true => Ok((before, after)),
                false => Err(unknown()),
            }
        }
        _ => Err(unknown()),
    }
}

/// The byte of each character that a byte-level vocabulary writes a byte
/// as, the inverse of `bytes_to_unicode` in OpenAI's `encoder.py`: a byte
/// that prints in Latin-1 is its own character and the others are the
/// characters from U+0100 on, in byte order.
pub(crate) fn byte_chars() -> HashMap<char, u8> {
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
    /// The text is split into words and each word starts as one token per
    /// byte, or per character for SentencePiece. Then pairs of neighbors
    /// merge into one token, the earliest merge of the vocabulary first
    /// and the leftmost pair first, until no two neighbors merge.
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
    /// token, such as `<|endoftext|>`, becomes that token. As in
    /// tokenizers, the added tokens split the text as written first. The
    /// normalizer then runs on each text between them, the added tokens
    /// with `normalized` split the result and each piece is split into
    /// words on its own.
    ///
    /// Fails with the first character that has a byte without a token.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, char> {
        let mut out = Vec::new();
        let Some(bpe) = &self.tokens.bpe else {
            self.encode_gpt2(text, false, &mut out)?;
            return Ok(out);
        };
        for_pieces(bpe, text, &mut out, |text, at, out| {
            self.encode_piece(bpe, text, at, out)
        })?;
        Ok(out)
    }

    /// As [`Encoder::encode`], but the names of added tokens are text.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, char> {
        let Some(bpe) = &self.tokens.bpe else {
            return self.encode(text);
        };
        let mut out = Vec::new();
        self.encode_piece(bpe, &bpe.normalizer.apply(text), 0, &mut out)?;
        Ok(out)
    }

    /// The tokens of the text that `pieces` join to, as
    /// [`Encoder::encode`] gives them, and for each token whether it ends
    /// in a piece marked `true`. A token can start in the piece before.
    pub fn encode_marked(
        &self,
        pieces: &[(String, bool)],
    ) -> Result<(Vec<u32>, Vec<bool>), String> {
        let text: String = pieces.iter().map(|p| p.0.as_str()).collect();
        let tokens = self
            .encode(&text)
            .map_err(|c| format!("the text has {c:?}, which the tokenizer has no token for"))?;
        // The bytes of the tokens spell the text as it is normalized and
        // split into words. The marked pieces span these bytes. A piece
        // ends where the text up to its end would end, since a `▁` that
        // SentencePiece puts before a text belongs to the piece after it.
        // An unknown token spells its own name and not the characters that
        // it stands for, so only the tokens themselves give that length. One
        // for characters on both sides of a border counts for the first piece.
        let unknown = match self.tokens.bpe.as_ref().map(|b| &b.alphabet) {
            Some(Alphabet::Chars(c)) => c.unk.is_some_and(|(id, _)| tokens.contains(&id)),
            _ => false,
        };
        let len = |&k: &u32| self.tokens.tokens[k as usize].len();
        let mut spans = Vec::new();
        let (mut at, mut from) = (0, 0);
        for (p, marked) in pieces {
            at += p.len();
            let to = match unknown {
                true => (self.encode(&text[..at]).unwrap_or_default().iter())
                    .map(len)
                    .sum(),
                false => self.spelled(&text[..at]),
            };
            if *marked {
                spans.push(from..to);
            }
            from = to;
        }
        let mut end = 0;
        let marks = (tokens.iter())
            .map(|k| {
                end += len(k);
                spans.iter().any(|s| s.start < end && end <= s.end)
            })
            .collect();
        if end != from {
            return Err(format!(
                "internal error: the tokens spell {end} bytes, the pieces {from}"
            ));
        }
        Ok((tokens, marks))
    }

    /// The length in bytes of what the tokens of `text` spell: the added
    /// tokens and the words that `encode` splits the rest into, with each
    /// SentencePiece `▁` the space that its token holds.
    fn spelled(&self, text: &str) -> usize {
        let Some(bpe) = &self.tokens.bpe else {
            return text.len();
        };
        let chars = matches!(bpe.alphabet, Alphabet::Chars(_));
        let len = |s: &str| match chars {
            true => s.len() - 2 * s.matches(SPACE).count(),
            false => s.len(),
        };
        let mut n = 0;
        let mut added = Vec::new();
        let _ = for_pieces(bpe, text, &mut added, |text, at, _| {
            n += match bpe.split {
                Split::Metaspace { prepend, .. } => len(&prepend.apply(text, at)),
                _ => len(text),
            };
            Ok(())
        });
        let tokens = &self.tokens.tokens;
        n + added
            .iter()
            .map(|&k| tokens[k as usize].len())
            .sum::<usize>()
    }

    /// Appends the tokens of `text`, which starts at byte `at` of the
    /// string, after normalization and added tokens.
    fn encode_piece(
        &self,
        bpe: &Bpe,
        text: &str,
        at: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), char> {
        let word_len: fn(&str) -> usize = match bpe.split {
            Split::Gpt2 { digits } => return self.encode_gpt2(text, digits, out),
            Split::Qwen2 => |s| qwen2_word_len(s, 1, false),
            Split::Llama3 => |s| qwen2_word_len(s, 3, false),
            // Only spaces before a number end otherwise than with Llama 3's.
            Split::Groups => |s| {
                let mut after = s
                    .char_indices()
                    .skip_while(|c| Class::of(c.1) == Class::Space);
                match after.next() {
                    Some((end, c)) if end > 0 && Class::of(c) == Class::Number => {
                        qwen2_word_len(&s[..end], 3, false)
                    }
                    _ => qwen2_word_len(s, 3, false),
                }
            },
            Split::Qwen35 => |s| qwen2_word_len(s, 1, true),
            Split::Cased => |s| cased_word_len(s, 3, true),
            Split::Nemotron3 => |s| cased_word_len(s, 1, false),
            Split::Flint => return flint_words(text, |word| self.encode_word(word, out)),
            Split::Whole => return self.encode_word(text, out),
            Split::Metaspace { prepend, split } => {
                let s = prepend.apply(text, at);
                if !split {
                    return self.encode_word(&s, out);
                }
                // Each `▁` after the start begins a word.
                let mut from = 0;
                for (i, _) in s.match_indices(SPACE).filter(|m| m.0 > 0) {
                    self.encode_word(&s[from..i], out)?;
                    from = i;
                }
                return self.encode_word(&s[from..], out);
            }
        };
        let mut rest = text;
        while !rest.is_empty() {
            let (word, r) = rest.split_at(word_len(rest));
            rest = r;
            self.encode_word(word, out)?;
        }
        Ok(())
    }

    /// Appends the tokens of `text` split into words by GPT-2's pattern.
    fn encode_gpt2(&self, text: &str, digits: bool, out: &mut Vec<u32>) -> Result<(), char> {
        let mut rest = text;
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
        let Some(bpe) = &self.tokens.bpe else {
            // Without a merge list, the id of the merged token is its rank.
            let start = out.len();
            self.encode_bytes(word, |b| self.ids.get([b].as_slice()).copied(), out)?;
            let mut joined = Vec::new();
            merge(out, start, |a, b| {
                joined.clear();
                joined.extend_from_slice(&tokens[a as usize]);
                joined.extend_from_slice(&tokens[b as usize]);
                let id = *self.ids.get(joined.as_slice())?;
                Some((id, id))
            });
            return Ok(());
        };
        if let Some(id) = bpe.whole.as_ref().and_then(|w| w.get(word.as_bytes())) {
            out.push(*id);
            return Ok(());
        }
        let start = out.len();
        match &bpe.alphabet {
            Alphabet::Bytes(bytes) => self.encode_bytes(word, |b| bytes[b as usize], out)?,
            Alphabet::Chars(c) => encode_chars(c, word, out)?,
        }
        merge(out, start, |a, b| bpe.merges.get(&(a, b)).copied());
        Ok(())
    }

    /// Appends the token of each byte of `word`.
    fn encode_bytes(
        &self,
        word: &str,
        token: impl Fn(u8) -> Option<u32>,
        out: &mut Vec<u32>,
    ) -> Result<(), char> {
        for (i, b) in word.bytes().enumerate() {
            let Some(id) = token(b) else {
                let at = (0..=i).rfind(|&i| word.is_char_boundary(i)).unwrap();
                return Err(word[at..].chars().next().unwrap());
            };
            out.push(id);
        }
        Ok(())
    }
}

/// Appends the token of each character of `word`, or the tokens of its
/// bytes, or the unknown token, as tokenizers' BPE does with
/// `byte_fallback`. An unknown token waits until the next character
/// that is a token or the end of the word, so with `fuse_unk` a run of
/// unknown characters becomes one, even across characters that become
/// bytes.
fn encode_chars(c: &Chars, word: &str, out: &mut Vec<u32>) -> Result<(), char> {
    let mut unknown = None;
    for ch in word.chars() {
        if let Some(&id) = c.chars.get(&ch) {
            out.extend(unknown.take());
            out.push(id);
            continue;
        }
        let mut buf = [0; 4];
        let bytes = ch.encode_utf8(&mut buf).bytes();
        let fallback: Option<Vec<u32>> = match c.bytes.is_empty() {
            true => None,
            false => bytes.map(|b| c.bytes[b as usize]).collect(),
        };
        if let Some(ids) = fallback {
            out.extend(ids);
            continue;
        }
        let Some((unk, fuse)) = c.unk else {
            return Err(ch);
        };
        match unknown.replace(unk) {
            Some(u) if !fuse => out.push(u),
            _ => {}
        }
    }
    out.extend(unknown);
    Ok(())
}

/// Splits `text` at the added tokens of `bpe` and normalizes the text
/// between them, as `Encoder::encode` does. Pushes the added tokens to
/// `out` and calls `piece` with each normalized text between them and its
/// offset.
fn for_pieces<F>(bpe: &Bpe, text: &str, out: &mut Vec<u32>, mut piece: F) -> Result<(), char>
where
    F: FnMut(&str, usize, &mut Vec<u32>) -> Result<(), char>,
{
    split_added(text, &bpe.raw, out, |text, at, out| {
        let text = bpe.normalizer.apply(text);
        // Only `Metaspace` reads `at`, and it comes after no normalizer,
        // so the offsets in the normalized text are those of the text.
        split_added(&text, &bpe.normalized, out, |text, at2, out| {
            piece(text, at + at2, out)
        })
    })
}

/// Splits `text` at the added tokens `added`, the longest first: the
/// match that starts first, and the longest of those, as tokenizers
/// finds them. Pushes the token of each match and calls `plain` with
/// each text between matches and its offset in `text`.
fn split_added<F>(text: &str, added: &Added, out: &mut Vec<u32>, mut plain: F) -> Result<(), char>
where
    F: FnMut(&str, usize, &mut Vec<u32>) -> Result<(), char>,
{
    let mut at = 0;
    while at < text.len() {
        let rest = &text[at..];
        let found = rest
            .char_indices()
            .find_map(|(i, _)| Some((i, added.at(&rest[i..])?)));
        let end = found.map_or(rest.len(), |f| f.0);
        if end > 0 {
            plain(&rest[..end], at, out)?;
        }
        at += end;
        if let Some((_, (len, id))) = found {
            out.push(id);
            at += len;
        }
    }
    Ok(())
}

/// Merges neighbors among `word[start..]` until no two of them merge, as
/// tokenizers' BPE does. `pair` gives the rank and the token of a pair
/// of tokens that merges. The pair with the lowest rank merges first and
/// the leftmost of those first.
///
/// A queue holds the pairs by rank and position. When a merge changes the
/// tokens of a pair that is still queued, the queued pair is skipped,
/// unless the tokens there now merge to the same token. Then they merge
/// at the rank that was queued, as in tokenizers.
fn merge(word: &mut Vec<u32>, start: usize, mut pair: impl FnMut(u32, u32) -> Option<(u32, u32)>) {
    let n = word.len() - start;
    if n < 2 {
        return;
    }
    let w = &mut word[start..];
    // The neighbors of each token, `n` for none on the right and
    // `usize::MAX` for none on the left, and whether it has merged into
    // the token on its left.
    let mut next: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut gone = vec![false; n];
    let mut queue = BinaryHeap::new();
    for i in 0..n - 1 {
        if let Some((rank, id)) = pair(w[i], w[i + 1]) {
            queue.push(Reverse((rank, i, id)));
        }
    }
    while let Some(Reverse((_, i, id))) = queue.pop() {
        let j = next[i];
        if gone[i] || j == n || pair(w[i], w[j]).map(|m| m.1) != Some(id) {
            continue;
        }
        w[i] = id;
        gone[j] = true;
        next[i] = next[j];
        if next[i] < n {
            prev[next[i]] = i;
        }
        let p = prev[i];
        if p != usize::MAX
            && let Some((rank, id)) = pair(w[p], w[i])
        {
            queue.push(Reverse((rank, p, id)));
        }
        if next[i] < n
            && let Some((rank, id)) = pair(w[i], w[next[i]])
        {
            queue.push(Reverse((rank, i, id)));
        }
    }
    let mut kept = start;
    for i in 0..n {
        if !gone[i] {
            word[kept] = word[start + i];
            kept += 1;
        }
    }
    word.truncate(kept);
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
/// the pattern of Qwen2's `tokenizer.json` splits it with `numbers` 1:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
///
/// A word is a contraction ending in either case, a run of letters with
/// at most one character before it that is no letter, number or line
/// break, up to `numbers` numbers, a run of other characters with at most
/// one space before it and the line breaks after it, or whitespace.
/// Whitespace up to its last line break is a word. Other whitespace leaves
/// its last character to the next word, unless the text ends there.
///
/// Llama 3's pattern is the same with `\p{N}{1,3}`, `numbers` 3. With
/// `marks`, the characters of `\p{M}` count as letters, which gives the
/// words of Qwen 3.5's pattern.
fn qwen2_word_len(s: &str, numbers: usize, marks: bool) -> usize {
    if let Some(n) = contraction(s) {
        return n;
    }
    let of = |c: char| match Class::of(c) {
        Class::Other if marks && within(&MARKS, c) => Class::Letter,
        class => class,
    };
    let letters = |from: usize| {
        let end = s[from..].find(|c| of(c) != Class::Letter);
        end.map_or(s.len(), |end| from + end)
    };
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    if of(first) == Class::Letter {
        return letters(0);
    }
    let second = chars.next().map(of);
    if before_letters(first) && second == Some(Class::Letter) {
        return letters(first.len_utf8());
    }
    plain_word_len(s, numbers, &['\r', '\n'], of)
}

/// The length in bytes of the first word of `s`, which is not empty, as
/// [`CASED_PATTERN`] splits it. A new word starts where a lowercase letter
/// comes before an uppercase one: `getHTTPResponse` is `get` and
/// `HTTPResponse`. A word is
///
/// - a run of letters that are not lowercase, then one of letters that are
///   not uppercase, at least one letter in all. At most one character that
///   is no letter, number or line break goes before them and a contraction
///   ending after them. Marks and letters without a case go in both runs,
/// - up to three numbers,
/// - a run of other characters with at most one space before it and the
///   line breaks and slashes after it,
/// - or whitespace, as in [`qwen2_word_len`].
///
/// Nemotron 3's pattern is the same without `contractions` and with `numbers`
/// 1 in place of 3.
fn cased_word_len(s: &str, numbers: usize, contractions: bool) -> usize {
    cased_letters(s, contractions)
        .unwrap_or_else(|| plain_word_len(s, numbers, &['\r', '\n', '/'], Class::of))
}

/// The length of the first word of `s` if it is one of letters, as
/// [`cased_word_len`] describes them.
fn cased_letters(s: &str, contractions: bool) -> Option<usize> {
    let upper = |c: char| within(&UPPER, c);
    let lower = |c: char| within(&LOWER, c);
    let letter = |c: char| within(&LETTERS, c) || within(&MARKS, c);
    let run = |from: usize, not: &dyn Fn(char) -> bool| {
        let end = s[from..].find(|c| !letter(c) || not(c));
        end.map_or(s.len(), |end| from + end)
    };
    // The end of both runs from `from` on if the second has a letter. If none
    // is left for it the regex gives it the last one without a case.
    let both = |from: usize| {
        let first = run(from, &lower);
        let end = run(first, &upper);
        if end > first {
            return Some(end);
        }
        let back = s[from..first].char_indices().rfind(|c| !upper(c.1));
        back.map(|(i, c)| from + i + c.len_utf8())
    };
    let first = s.chars().next().unwrap();
    let from = if before_letters(first) {
        first.len_utf8()
    } else {
        0
    };
    // A mark may go before the letters or be the first of them.
    let only_upper = || Some(run(from, &lower)).filter(|&end| end > from);
    let end = both(from).or_else(|| both(0)).or_else(only_upper)?;
    let more = contraction(&s[end..]).filter(|_| contractions);
    Some(end + more.unwrap_or(0))
}

/// Calls `word` with each word of `text` as [`FLINT_PATTERNS`] split it. The
/// first two cut out groups of up to three numbers and runs of Chinese and
/// Japanese characters. The third splits each part on its own, as
/// [`cased_word_len`] does but for the run of other characters: it has only
/// punctuation and symbols and ends with line breaks. What is none of it, such
/// as control characters, is a word up to where the next one starts.
fn flint_words<E>(text: &str, mut word: impl FnMut(&str) -> Result<(), E>) -> Result<(), E> {
    let part = |c: char| match c {
        '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{30FF}' => Class::Letter,
        c if Class::of(c) == Class::Number => Class::Number,
        _ => Class::Other,
    };
    let sign = |c: char| match Class::of(c) {
        Class::Other if !within(&SIGNS, c) => Class::Letter,
        class => class,
    };
    let word_len = |s: &str| {
        // Letters come first, so what `sign` takes for one here is in no word.
        let none = |s: &str| {
            sign(s.chars().next().unwrap()) == Class::Letter && cased_letters(s, true).is_none()
        };
        if none(s) {
            let next = s.char_indices().map(|(i, _)| i).find(|&i| !none(&s[i..]));
            return next.unwrap_or(s.len());
        }
        cased_letters(s, true).unwrap_or_else(|| plain_word_len(s, 0, &['\r', '\n'], sign))
    };
    let mut rest = text;
    while let Some(first) = rest.chars().next().map(part) {
        let most = if first == Class::Number {
            3
        } else {
            usize::MAX
        };
        let run = rest
            .char_indices()
            .take(most)
            .take_while(|c| part(c.1) == first);
        let (i, last) = run.last().unwrap();
        let (mut piece, after) = rest.split_at(i + last.len_utf8());
        rest = after;
        if first == Class::Number {
            word(piece)?;
            continue;
        }
        while !piece.is_empty() {
            let (w, after) = piece.split_at(word_len(piece));
            word(w)?;
            piece = after;
        }
    }
    Ok(())
}

/// Whether the patterns take `c` into the word of the letters after it.
fn before_letters(c: char) -> bool {
    !matches!(c, '\r' | '\n') && matches!(Class::of(c), Class::Other | Class::Space)
}

/// The length of the first word of `s` if it is none of letters: up to
/// `numbers` numbers, other characters with those of `after` that follow or
/// whitespace. `of` gives the class of a character.
fn plain_word_len(s: &str, numbers: usize, after: &[char], of: impl Fn(char) -> Class) -> usize {
    let run = |from: usize, class: Class| {
        let end = s[from..].find(|c| of(c) != class);
        end.map_or(s.len(), |end| from + end)
    };
    let others = |from: usize| {
        let end = run(from, Class::Other);
        end + s[end..]
            .find(|c| !after.contains(&c))
            .unwrap_or(s.len() - end)
    };
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    match of(first) {
        Class::Number => {
            let run = s.char_indices().take_while(|c| of(c.1) == Class::Number);
            let (i, last) = run.take(numbers).last().unwrap();
            i + last.len_utf8()
        }
        Class::Space if first == ' ' && chars.next().map(&of) == Some(Class::Other) => others(1),
        Class::Space => {
            let end = run(0, Class::Space);
            if let Some(i) = s[..end].rfind(['\r', '\n']) {
                return i + 1;
            }
            let last = s[..end].chars().next_back().unwrap().len_utf8();
            if end < s.len() && last < end {
                end - last
            } else {
                end
            }
        }
        _ => others(0),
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
    /// The class of `c` in Unicode 16, the version of the regex engines of
    /// tokenizers 0.23 and tiktoken 0.14. A character added later is
    /// `Other` for them, as it is unassigned there. Rust's own letters and
    /// numbers follow the toolchain's newer version. Rust's
    /// `is_whitespace` is `\s`: the White_Space property has not changed
    /// since Unicode 6.
    fn of(c: char) -> Class {
        if c.is_whitespace() {
            Class::Space
        } else if within(&NUMBERS, c) {
            Class::Number
        } else if within(&LETTERS, c) {
            Class::Letter
        } else {
            Class::Other
        }
    }
}

/// Whether `c` is in `ranges`, one of the tables below.
fn within(ranges: &[u32], c: char) -> bool {
    ranges.partition_point(|&b| b <= c as u32) % 2 == 1
}

// The characters of `\p{L}`, of `\p{N}`, of `\p{M}`, of `\p{Lu}` and
// `\p{Lt}`, of `\p{Ll}` and of `\p{P}` and `\p{S}`, the general categories L,
// N, M, Lu, Lt, Ll, P and S in `UnicodeData.txt` of Unicode 16.0, as ranges `start, end, start, end,
// ...`, each end exclusive. The license of the Unicode data is in
// `NOTICE.md`.
#[rustfmt::skip]
static LETTERS: [u32; 1354] = [
    0x41, 0x5B, 0x61, 0x7B, 0xAA, 0xAB, 0xB5, 0xB6, 0xBA, 0xBB, 0xC0, 0xD7,
    0xD8, 0xF7, 0xF8, 0x2C2, 0x2C6, 0x2D2, 0x2E0, 0x2E5, 0x2EC, 0x2ED, 0x2EE,
    0x2EF, 0x370, 0x375, 0x376, 0x378, 0x37A, 0x37E, 0x37F, 0x380, 0x386, 0x387,
    0x388, 0x38B, 0x38C, 0x38D, 0x38E, 0x3A2, 0x3A3, 0x3F6, 0x3F7, 0x482, 0x48A,
    0x530, 0x531, 0x557, 0x559, 0x55A, 0x560, 0x589, 0x5D0, 0x5EB, 0x5EF, 0x5F3,
    0x620, 0x64B, 0x66E, 0x670, 0x671, 0x6D4, 0x6D5, 0x6D6, 0x6E5, 0x6E7, 0x6EE,
    0x6F0, 0x6FA, 0x6FD, 0x6FF, 0x700, 0x710, 0x711, 0x712, 0x730, 0x74D, 0x7A6,
    0x7B1, 0x7B2, 0x7CA, 0x7EB, 0x7F4, 0x7F6, 0x7FA, 0x7FB, 0x800, 0x816, 0x81A,
    0x81B, 0x824, 0x825, 0x828, 0x829, 0x840, 0x859, 0x860, 0x86B, 0x870, 0x888,
    0x889, 0x88F, 0x8A0, 0x8CA, 0x904, 0x93A, 0x93D, 0x93E, 0x950, 0x951, 0x958,
    0x962, 0x971, 0x981, 0x985, 0x98D, 0x98F, 0x991, 0x993, 0x9A9, 0x9AA, 0x9B1,
    0x9B2, 0x9B3, 0x9B6, 0x9BA, 0x9BD, 0x9BE, 0x9CE, 0x9CF, 0x9DC, 0x9DE, 0x9DF,
    0x9E2, 0x9F0, 0x9F2, 0x9FC, 0x9FD, 0xA05, 0xA0B, 0xA0F, 0xA11, 0xA13, 0xA29,
    0xA2A, 0xA31, 0xA32, 0xA34, 0xA35, 0xA37, 0xA38, 0xA3A, 0xA59, 0xA5D, 0xA5E,
    0xA5F, 0xA72, 0xA75, 0xA85, 0xA8E, 0xA8F, 0xA92, 0xA93, 0xAA9, 0xAAA, 0xAB1,
    0xAB2, 0xAB4, 0xAB5, 0xABA, 0xABD, 0xABE, 0xAD0, 0xAD1, 0xAE0, 0xAE2, 0xAF9,
    0xAFA, 0xB05, 0xB0D, 0xB0F, 0xB11, 0xB13, 0xB29, 0xB2A, 0xB31, 0xB32, 0xB34,
    0xB35, 0xB3A, 0xB3D, 0xB3E, 0xB5C, 0xB5E, 0xB5F, 0xB62, 0xB71, 0xB72, 0xB83,
    0xB84, 0xB85, 0xB8B, 0xB8E, 0xB91, 0xB92, 0xB96, 0xB99, 0xB9B, 0xB9C, 0xB9D,
    0xB9E, 0xBA0, 0xBA3, 0xBA5, 0xBA8, 0xBAB, 0xBAE, 0xBBA, 0xBD0, 0xBD1, 0xC05,
    0xC0D, 0xC0E, 0xC11, 0xC12, 0xC29, 0xC2A, 0xC3A, 0xC3D, 0xC3E, 0xC58, 0xC5B,
    0xC5D, 0xC5E, 0xC60, 0xC62, 0xC80, 0xC81, 0xC85, 0xC8D, 0xC8E, 0xC91, 0xC92,
    0xCA9, 0xCAA, 0xCB4, 0xCB5, 0xCBA, 0xCBD, 0xCBE, 0xCDD, 0xCDF, 0xCE0, 0xCE2,
    0xCF1, 0xCF3, 0xD04, 0xD0D, 0xD0E, 0xD11, 0xD12, 0xD3B, 0xD3D, 0xD3E, 0xD4E,
    0xD4F, 0xD54, 0xD57, 0xD5F, 0xD62, 0xD7A, 0xD80, 0xD85, 0xD97, 0xD9A, 0xDB2,
    0xDB3, 0xDBC, 0xDBD, 0xDBE, 0xDC0, 0xDC7, 0xE01, 0xE31, 0xE32, 0xE34, 0xE40,
    0xE47, 0xE81, 0xE83, 0xE84, 0xE85, 0xE86, 0xE8B, 0xE8C, 0xEA4, 0xEA5, 0xEA6,
    0xEA7, 0xEB1, 0xEB2, 0xEB4, 0xEBD, 0xEBE, 0xEC0, 0xEC5, 0xEC6, 0xEC7, 0xEDC,
    0xEE0, 0xF00, 0xF01, 0xF40, 0xF48, 0xF49, 0xF6D, 0xF88, 0xF8D, 0x1000,
    0x102B, 0x103F, 0x1040, 0x1050, 0x1056, 0x105A, 0x105E, 0x1061, 0x1062,
    0x1065, 0x1067, 0x106E, 0x1071, 0x1075, 0x1082, 0x108E, 0x108F, 0x10A0,
    0x10C6, 0x10C7, 0x10C8, 0x10CD, 0x10CE, 0x10D0, 0x10FB, 0x10FC, 0x1249,
    0x124A, 0x124E, 0x1250, 0x1257, 0x1258, 0x1259, 0x125A, 0x125E, 0x1260,
    0x1289, 0x128A, 0x128E, 0x1290, 0x12B1, 0x12B2, 0x12B6, 0x12B8, 0x12BF,
    0x12C0, 0x12C1, 0x12C2, 0x12C6, 0x12C8, 0x12D7, 0x12D8, 0x1311, 0x1312,
    0x1316, 0x1318, 0x135B, 0x1380, 0x1390, 0x13A0, 0x13F6, 0x13F8, 0x13FE,
    0x1401, 0x166D, 0x166F, 0x1680, 0x1681, 0x169B, 0x16A0, 0x16EB, 0x16F1,
    0x16F9, 0x1700, 0x1712, 0x171F, 0x1732, 0x1740, 0x1752, 0x1760, 0x176D,
    0x176E, 0x1771, 0x1780, 0x17B4, 0x17D7, 0x17D8, 0x17DC, 0x17DD, 0x1820,
    0x1879, 0x1880, 0x1885, 0x1887, 0x18A9, 0x18AA, 0x18AB, 0x18B0, 0x18F6,
    0x1900, 0x191F, 0x1950, 0x196E, 0x1970, 0x1975, 0x1980, 0x19AC, 0x19B0,
    0x19CA, 0x1A00, 0x1A17, 0x1A20, 0x1A55, 0x1AA7, 0x1AA8, 0x1B05, 0x1B34,
    0x1B45, 0x1B4D, 0x1B83, 0x1BA1, 0x1BAE, 0x1BB0, 0x1BBA, 0x1BE6, 0x1C00,
    0x1C24, 0x1C4D, 0x1C50, 0x1C5A, 0x1C7E, 0x1C80, 0x1C8B, 0x1C90, 0x1CBB,
    0x1CBD, 0x1CC0, 0x1CE9, 0x1CED, 0x1CEE, 0x1CF4, 0x1CF5, 0x1CF7, 0x1CFA,
    0x1CFB, 0x1D00, 0x1DC0, 0x1E00, 0x1F16, 0x1F18, 0x1F1E, 0x1F20, 0x1F46,
    0x1F48, 0x1F4E, 0x1F50, 0x1F58, 0x1F59, 0x1F5A, 0x1F5B, 0x1F5C, 0x1F5D,
    0x1F5E, 0x1F5F, 0x1F7E, 0x1F80, 0x1FB5, 0x1FB6, 0x1FBD, 0x1FBE, 0x1FBF,
    0x1FC2, 0x1FC5, 0x1FC6, 0x1FCD, 0x1FD0, 0x1FD4, 0x1FD6, 0x1FDC, 0x1FE0,
    0x1FED, 0x1FF2, 0x1FF5, 0x1FF6, 0x1FFD, 0x2071, 0x2072, 0x207F, 0x2080,
    0x2090, 0x209D, 0x2102, 0x2103, 0x2107, 0x2108, 0x210A, 0x2114, 0x2115,
    0x2116, 0x2119, 0x211E, 0x2124, 0x2125, 0x2126, 0x2127, 0x2128, 0x2129,
    0x212A, 0x212E, 0x212F, 0x213A, 0x213C, 0x2140, 0x2145, 0x214A, 0x214E,
    0x214F, 0x2183, 0x2185, 0x2C00, 0x2CE5, 0x2CEB, 0x2CEF, 0x2CF2, 0x2CF4,
    0x2D00, 0x2D26, 0x2D27, 0x2D28, 0x2D2D, 0x2D2E, 0x2D30, 0x2D68, 0x2D6F,
    0x2D70, 0x2D80, 0x2D97, 0x2DA0, 0x2DA7, 0x2DA8, 0x2DAF, 0x2DB0, 0x2DB7,
    0x2DB8, 0x2DBF, 0x2DC0, 0x2DC7, 0x2DC8, 0x2DCF, 0x2DD0, 0x2DD7, 0x2DD8,
    0x2DDF, 0x2E2F, 0x2E30, 0x3005, 0x3007, 0x3031, 0x3036, 0x303B, 0x303D,
    0x3041, 0x3097, 0x309D, 0x30A0, 0x30A1, 0x30FB, 0x30FC, 0x3100, 0x3105,
    0x3130, 0x3131, 0x318F, 0x31A0, 0x31C0, 0x31F0, 0x3200, 0x3400, 0x4DC0,
    0x4E00, 0xA48D, 0xA4D0, 0xA4FE, 0xA500, 0xA60D, 0xA610, 0xA620, 0xA62A,
    0xA62C, 0xA640, 0xA66F, 0xA67F, 0xA69E, 0xA6A0, 0xA6E6, 0xA717, 0xA720,
    0xA722, 0xA789, 0xA78B, 0xA7CE, 0xA7D0, 0xA7D2, 0xA7D3, 0xA7D4, 0xA7D5,
    0xA7DD, 0xA7F2, 0xA802, 0xA803, 0xA806, 0xA807, 0xA80B, 0xA80C, 0xA823,
    0xA840, 0xA874, 0xA882, 0xA8B4, 0xA8F2, 0xA8F8, 0xA8FB, 0xA8FC, 0xA8FD,
    0xA8FF, 0xA90A, 0xA926, 0xA930, 0xA947, 0xA960, 0xA97D, 0xA984, 0xA9B3,
    0xA9CF, 0xA9D0, 0xA9E0, 0xA9E5, 0xA9E6, 0xA9F0, 0xA9FA, 0xA9FF, 0xAA00,
    0xAA29, 0xAA40, 0xAA43, 0xAA44, 0xAA4C, 0xAA60, 0xAA77, 0xAA7A, 0xAA7B,
    0xAA7E, 0xAAB0, 0xAAB1, 0xAAB2, 0xAAB5, 0xAAB7, 0xAAB9, 0xAABE, 0xAAC0,
    0xAAC1, 0xAAC2, 0xAAC3, 0xAADB, 0xAADE, 0xAAE0, 0xAAEB, 0xAAF2, 0xAAF5,
    0xAB01, 0xAB07, 0xAB09, 0xAB0F, 0xAB11, 0xAB17, 0xAB20, 0xAB27, 0xAB28,
    0xAB2F, 0xAB30, 0xAB5B, 0xAB5C, 0xAB6A, 0xAB70, 0xABE3, 0xAC00, 0xD7A4,
    0xD7B0, 0xD7C7, 0xD7CB, 0xD7FC, 0xF900, 0xFA6E, 0xFA70, 0xFADA, 0xFB00,
    0xFB07, 0xFB13, 0xFB18, 0xFB1D, 0xFB1E, 0xFB1F, 0xFB29, 0xFB2A, 0xFB37,
    0xFB38, 0xFB3D, 0xFB3E, 0xFB3F, 0xFB40, 0xFB42, 0xFB43, 0xFB45, 0xFB46,
    0xFBB2, 0xFBD3, 0xFD3E, 0xFD50, 0xFD90, 0xFD92, 0xFDC8, 0xFDF0, 0xFDFC,
    0xFE70, 0xFE75, 0xFE76, 0xFEFD, 0xFF21, 0xFF3B, 0xFF41, 0xFF5B, 0xFF66,
    0xFFBF, 0xFFC2, 0xFFC8, 0xFFCA, 0xFFD0, 0xFFD2, 0xFFD8, 0xFFDA, 0xFFDD,
    0x10000, 0x1000C, 0x1000D, 0x10027, 0x10028, 0x1003B, 0x1003C, 0x1003E,
    0x1003F, 0x1004E, 0x10050, 0x1005E, 0x10080, 0x100FB, 0x10280, 0x1029D,
    0x102A0, 0x102D1, 0x10300, 0x10320, 0x1032D, 0x10341, 0x10342, 0x1034A,
    0x10350, 0x10376, 0x10380, 0x1039E, 0x103A0, 0x103C4, 0x103C8, 0x103D0,
    0x10400, 0x1049E, 0x104B0, 0x104D4, 0x104D8, 0x104FC, 0x10500, 0x10528,
    0x10530, 0x10564, 0x10570, 0x1057B, 0x1057C, 0x1058B, 0x1058C, 0x10593,
    0x10594, 0x10596, 0x10597, 0x105A2, 0x105A3, 0x105B2, 0x105B3, 0x105BA,
    0x105BB, 0x105BD, 0x105C0, 0x105F4, 0x10600, 0x10737, 0x10740, 0x10756,
    0x10760, 0x10768, 0x10780, 0x10786, 0x10787, 0x107B1, 0x107B2, 0x107BB,
    0x10800, 0x10806, 0x10808, 0x10809, 0x1080A, 0x10836, 0x10837, 0x10839,
    0x1083C, 0x1083D, 0x1083F, 0x10856, 0x10860, 0x10877, 0x10880, 0x1089F,
    0x108E0, 0x108F3, 0x108F4, 0x108F6, 0x10900, 0x10916, 0x10920, 0x1093A,
    0x10980, 0x109B8, 0x109BE, 0x109C0, 0x10A00, 0x10A01, 0x10A10, 0x10A14,
    0x10A15, 0x10A18, 0x10A19, 0x10A36, 0x10A60, 0x10A7D, 0x10A80, 0x10A9D,
    0x10AC0, 0x10AC8, 0x10AC9, 0x10AE5, 0x10B00, 0x10B36, 0x10B40, 0x10B56,
    0x10B60, 0x10B73, 0x10B80, 0x10B92, 0x10C00, 0x10C49, 0x10C80, 0x10CB3,
    0x10CC0, 0x10CF3, 0x10D00, 0x10D24, 0x10D4A, 0x10D66, 0x10D6F, 0x10D86,
    0x10E80, 0x10EAA, 0x10EB0, 0x10EB2, 0x10EC2, 0x10EC5, 0x10F00, 0x10F1D,
    0x10F27, 0x10F28, 0x10F30, 0x10F46, 0x10F70, 0x10F82, 0x10FB0, 0x10FC5,
    0x10FE0, 0x10FF7, 0x11003, 0x11038, 0x11071, 0x11073, 0x11075, 0x11076,
    0x11083, 0x110B0, 0x110D0, 0x110E9, 0x11103, 0x11127, 0x11144, 0x11145,
    0x11147, 0x11148, 0x11150, 0x11173, 0x11176, 0x11177, 0x11183, 0x111B3,
    0x111C1, 0x111C5, 0x111DA, 0x111DB, 0x111DC, 0x111DD, 0x11200, 0x11212,
    0x11213, 0x1122C, 0x1123F, 0x11241, 0x11280, 0x11287, 0x11288, 0x11289,
    0x1128A, 0x1128E, 0x1128F, 0x1129E, 0x1129F, 0x112A9, 0x112B0, 0x112DF,
    0x11305, 0x1130D, 0x1130F, 0x11311, 0x11313, 0x11329, 0x1132A, 0x11331,
    0x11332, 0x11334, 0x11335, 0x1133A, 0x1133D, 0x1133E, 0x11350, 0x11351,
    0x1135D, 0x11362, 0x11380, 0x1138A, 0x1138B, 0x1138C, 0x1138E, 0x1138F,
    0x11390, 0x113B6, 0x113B7, 0x113B8, 0x113D1, 0x113D2, 0x113D3, 0x113D4,
    0x11400, 0x11435, 0x11447, 0x1144B, 0x1145F, 0x11462, 0x11480, 0x114B0,
    0x114C4, 0x114C6, 0x114C7, 0x114C8, 0x11580, 0x115AF, 0x115D8, 0x115DC,
    0x11600, 0x11630, 0x11644, 0x11645, 0x11680, 0x116AB, 0x116B8, 0x116B9,
    0x11700, 0x1171B, 0x11740, 0x11747, 0x11800, 0x1182C, 0x118A0, 0x118E0,
    0x118FF, 0x11907, 0x11909, 0x1190A, 0x1190C, 0x11914, 0x11915, 0x11917,
    0x11918, 0x11930, 0x1193F, 0x11940, 0x11941, 0x11942, 0x119A0, 0x119A8,
    0x119AA, 0x119D1, 0x119E1, 0x119E2, 0x119E3, 0x119E4, 0x11A00, 0x11A01,
    0x11A0B, 0x11A33, 0x11A3A, 0x11A3B, 0x11A50, 0x11A51, 0x11A5C, 0x11A8A,
    0x11A9D, 0x11A9E, 0x11AB0, 0x11AF9, 0x11BC0, 0x11BE1, 0x11C00, 0x11C09,
    0x11C0A, 0x11C2F, 0x11C40, 0x11C41, 0x11C72, 0x11C90, 0x11D00, 0x11D07,
    0x11D08, 0x11D0A, 0x11D0B, 0x11D31, 0x11D46, 0x11D47, 0x11D60, 0x11D66,
    0x11D67, 0x11D69, 0x11D6A, 0x11D8A, 0x11D98, 0x11D99, 0x11EE0, 0x11EF3,
    0x11F02, 0x11F03, 0x11F04, 0x11F11, 0x11F12, 0x11F34, 0x11FB0, 0x11FB1,
    0x12000, 0x1239A, 0x12480, 0x12544, 0x12F90, 0x12FF1, 0x13000, 0x13430,
    0x13441, 0x13447, 0x13460, 0x143FB, 0x14400, 0x14647, 0x16100, 0x1611E,
    0x16800, 0x16A39, 0x16A40, 0x16A5F, 0x16A70, 0x16ABF, 0x16AD0, 0x16AEE,
    0x16B00, 0x16B30, 0x16B40, 0x16B44, 0x16B63, 0x16B78, 0x16B7D, 0x16B90,
    0x16D40, 0x16D6D, 0x16E40, 0x16E80, 0x16F00, 0x16F4B, 0x16F50, 0x16F51,
    0x16F93, 0x16FA0, 0x16FE0, 0x16FE2, 0x16FE3, 0x16FE4, 0x17000, 0x187F8,
    0x18800, 0x18CD6, 0x18CFF, 0x18D09, 0x1AFF0, 0x1AFF4, 0x1AFF5, 0x1AFFC,
    0x1AFFD, 0x1AFFF, 0x1B000, 0x1B123, 0x1B132, 0x1B133, 0x1B150, 0x1B153,
    0x1B155, 0x1B156, 0x1B164, 0x1B168, 0x1B170, 0x1B2FC, 0x1BC00, 0x1BC6B,
    0x1BC70, 0x1BC7D, 0x1BC80, 0x1BC89, 0x1BC90, 0x1BC9A, 0x1D400, 0x1D455,
    0x1D456, 0x1D49D, 0x1D49E, 0x1D4A0, 0x1D4A2, 0x1D4A3, 0x1D4A5, 0x1D4A7,
    0x1D4A9, 0x1D4AD, 0x1D4AE, 0x1D4BA, 0x1D4BB, 0x1D4BC, 0x1D4BD, 0x1D4C4,
    0x1D4C5, 0x1D506, 0x1D507, 0x1D50B, 0x1D50D, 0x1D515, 0x1D516, 0x1D51D,
    0x1D51E, 0x1D53A, 0x1D53B, 0x1D53F, 0x1D540, 0x1D545, 0x1D546, 0x1D547,
    0x1D54A, 0x1D551, 0x1D552, 0x1D6A6, 0x1D6A8, 0x1D6C1, 0x1D6C2, 0x1D6DB,
    0x1D6DC, 0x1D6FB, 0x1D6FC, 0x1D715, 0x1D716, 0x1D735, 0x1D736, 0x1D74F,
    0x1D750, 0x1D76F, 0x1D770, 0x1D789, 0x1D78A, 0x1D7A9, 0x1D7AA, 0x1D7C3,
    0x1D7C4, 0x1D7CC, 0x1DF00, 0x1DF1F, 0x1DF25, 0x1DF2B, 0x1E030, 0x1E06E,
    0x1E100, 0x1E12D, 0x1E137, 0x1E13E, 0x1E14E, 0x1E14F, 0x1E290, 0x1E2AE,
    0x1E2C0, 0x1E2EC, 0x1E4D0, 0x1E4EC, 0x1E5D0, 0x1E5EE, 0x1E5F0, 0x1E5F1,
    0x1E7E0, 0x1E7E7, 0x1E7E8, 0x1E7EC, 0x1E7ED, 0x1E7EF, 0x1E7F0, 0x1E7FF,
    0x1E800, 0x1E8C5, 0x1E900, 0x1E944, 0x1E94B, 0x1E94C, 0x1EE00, 0x1EE04,
    0x1EE05, 0x1EE20, 0x1EE21, 0x1EE23, 0x1EE24, 0x1EE25, 0x1EE27, 0x1EE28,
    0x1EE29, 0x1EE33, 0x1EE34, 0x1EE38, 0x1EE39, 0x1EE3A, 0x1EE3B, 0x1EE3C,
    0x1EE42, 0x1EE43, 0x1EE47, 0x1EE48, 0x1EE49, 0x1EE4A, 0x1EE4B, 0x1EE4C,
    0x1EE4D, 0x1EE50, 0x1EE51, 0x1EE53, 0x1EE54, 0x1EE55, 0x1EE57, 0x1EE58,
    0x1EE59, 0x1EE5A, 0x1EE5B, 0x1EE5C, 0x1EE5D, 0x1EE5E, 0x1EE5F, 0x1EE60,
    0x1EE61, 0x1EE63, 0x1EE64, 0x1EE65, 0x1EE67, 0x1EE6B, 0x1EE6C, 0x1EE73,
    0x1EE74, 0x1EE78, 0x1EE79, 0x1EE7D, 0x1EE7E, 0x1EE7F, 0x1EE80, 0x1EE8A,
    0x1EE8B, 0x1EE9C, 0x1EEA1, 0x1EEA4, 0x1EEA5, 0x1EEAA, 0x1EEAB, 0x1EEBC,
    0x20000, 0x2A6E0, 0x2A700, 0x2B73A, 0x2B740, 0x2B81E, 0x2B820, 0x2CEA2,
    0x2CEB0, 0x2EBE1, 0x2EBF0, 0x2EE5E, 0x2F800, 0x2FA1E, 0x30000, 0x3134B,
    0x31350, 0x323B0,
];

#[rustfmt::skip]
static NUMBERS: [u32; 288] = [
    0x30, 0x3A, 0xB2, 0xB4, 0xB9, 0xBA, 0xBC, 0xBF, 0x660, 0x66A, 0x6F0, 0x6FA,
    0x7C0, 0x7CA, 0x966, 0x970, 0x9E6, 0x9F0, 0x9F4, 0x9FA, 0xA66, 0xA70, 0xAE6,
    0xAF0, 0xB66, 0xB70, 0xB72, 0xB78, 0xBE6, 0xBF3, 0xC66, 0xC70, 0xC78, 0xC7F,
    0xCE6, 0xCF0, 0xD58, 0xD5F, 0xD66, 0xD79, 0xDE6, 0xDF0, 0xE50, 0xE5A, 0xED0,
    0xEDA, 0xF20, 0xF34, 0x1040, 0x104A, 0x1090, 0x109A, 0x1369, 0x137D, 0x16EE,
    0x16F1, 0x17E0, 0x17EA, 0x17F0, 0x17FA, 0x1810, 0x181A, 0x1946, 0x1950,
    0x19D0, 0x19DB, 0x1A80, 0x1A8A, 0x1A90, 0x1A9A, 0x1B50, 0x1B5A, 0x1BB0,
    0x1BBA, 0x1C40, 0x1C4A, 0x1C50, 0x1C5A, 0x2070, 0x2071, 0x2074, 0x207A,
    0x2080, 0x208A, 0x2150, 0x2183, 0x2185, 0x218A, 0x2460, 0x249C, 0x24EA,
    0x2500, 0x2776, 0x2794, 0x2CFD, 0x2CFE, 0x3007, 0x3008, 0x3021, 0x302A,
    0x3038, 0x303B, 0x3192, 0x3196, 0x3220, 0x322A, 0x3248, 0x3250, 0x3251,
    0x3260, 0x3280, 0x328A, 0x32B1, 0x32C0, 0xA620, 0xA62A, 0xA6E6, 0xA6F0,
    0xA830, 0xA836, 0xA8D0, 0xA8DA, 0xA900, 0xA90A, 0xA9D0, 0xA9DA, 0xA9F0,
    0xA9FA, 0xAA50, 0xAA5A, 0xABF0, 0xABFA, 0xFF10, 0xFF1A, 0x10107, 0x10134,
    0x10140, 0x10179, 0x1018A, 0x1018C, 0x102E1, 0x102FC, 0x10320, 0x10324,
    0x10341, 0x10342, 0x1034A, 0x1034B, 0x103D1, 0x103D6, 0x104A0, 0x104AA,
    0x10858, 0x10860, 0x10879, 0x10880, 0x108A7, 0x108B0, 0x108FB, 0x10900,
    0x10916, 0x1091C, 0x109BC, 0x109BE, 0x109C0, 0x109D0, 0x109D2, 0x10A00,
    0x10A40, 0x10A49, 0x10A7D, 0x10A7F, 0x10A9D, 0x10AA0, 0x10AEB, 0x10AF0,
    0x10B58, 0x10B60, 0x10B78, 0x10B80, 0x10BA9, 0x10BB0, 0x10CFA, 0x10D00,
    0x10D30, 0x10D3A, 0x10D40, 0x10D4A, 0x10E60, 0x10E7F, 0x10F1D, 0x10F27,
    0x10F51, 0x10F55, 0x10FC5, 0x10FCC, 0x11052, 0x11070, 0x110F0, 0x110FA,
    0x11136, 0x11140, 0x111D0, 0x111DA, 0x111E1, 0x111F5, 0x112F0, 0x112FA,
    0x11450, 0x1145A, 0x114D0, 0x114DA, 0x11650, 0x1165A, 0x116C0, 0x116CA,
    0x116D0, 0x116E4, 0x11730, 0x1173C, 0x118E0, 0x118F3, 0x11950, 0x1195A,
    0x11BF0, 0x11BFA, 0x11C50, 0x11C6D, 0x11D50, 0x11D5A, 0x11DA0, 0x11DAA,
    0x11F50, 0x11F5A, 0x11FC0, 0x11FD5, 0x12400, 0x1246F, 0x16130, 0x1613A,
    0x16A60, 0x16A6A, 0x16AC0, 0x16ACA, 0x16B50, 0x16B5A, 0x16B5B, 0x16B62,
    0x16D70, 0x16D7A, 0x16E80, 0x16E97, 0x1CCF0, 0x1CCFA, 0x1D2C0, 0x1D2D4,
    0x1D2E0, 0x1D2F4, 0x1D360, 0x1D379, 0x1D7CE, 0x1D800, 0x1E140, 0x1E14A,
    0x1E2F0, 0x1E2FA, 0x1E4F0, 0x1E4FA, 0x1E5F1, 0x1E5FB, 0x1E8C7, 0x1E8D0,
    0x1E950, 0x1E95A, 0x1EC71, 0x1ECAC, 0x1ECAD, 0x1ECB0, 0x1ECB1, 0x1ECB5,
    0x1ED01, 0x1ED2E, 0x1ED2F, 0x1ED3E, 0x1F100, 0x1F10D, 0x1FBF0, 0x1FBFA,
];

#[rustfmt::skip]
static MARKS: [u32; 642] = [
    0x300, 0x370, 0x483, 0x48A, 0x591, 0x5BE, 0x5BF, 0x5C0, 0x5C1, 0x5C3, 0x5C4,
    0x5C6, 0x5C7, 0x5C8, 0x610, 0x61B, 0x64B, 0x660, 0x670, 0x671, 0x6D6, 0x6DD,
    0x6DF, 0x6E5, 0x6E7, 0x6E9, 0x6EA, 0x6EE, 0x711, 0x712, 0x730, 0x74B, 0x7A6,
    0x7B1, 0x7EB, 0x7F4, 0x7FD, 0x7FE, 0x816, 0x81A, 0x81B, 0x824, 0x825, 0x828,
    0x829, 0x82E, 0x859, 0x85C, 0x897, 0x8A0, 0x8CA, 0x8E2, 0x8E3, 0x904, 0x93A,
    0x93D, 0x93E, 0x950, 0x951, 0x958, 0x962, 0x964, 0x981, 0x984, 0x9BC, 0x9BD,
    0x9BE, 0x9C5, 0x9C7, 0x9C9, 0x9CB, 0x9CE, 0x9D7, 0x9D8, 0x9E2, 0x9E4, 0x9FE,
    0x9FF, 0xA01, 0xA04, 0xA3C, 0xA3D, 0xA3E, 0xA43, 0xA47, 0xA49, 0xA4B, 0xA4E,
    0xA51, 0xA52, 0xA70, 0xA72, 0xA75, 0xA76, 0xA81, 0xA84, 0xABC, 0xABD, 0xABE,
    0xAC6, 0xAC7, 0xACA, 0xACB, 0xACE, 0xAE2, 0xAE4, 0xAFA, 0xB00, 0xB01, 0xB04,
    0xB3C, 0xB3D, 0xB3E, 0xB45, 0xB47, 0xB49, 0xB4B, 0xB4E, 0xB55, 0xB58, 0xB62,
    0xB64, 0xB82, 0xB83, 0xBBE, 0xBC3, 0xBC6, 0xBC9, 0xBCA, 0xBCE, 0xBD7, 0xBD8,
    0xC00, 0xC05, 0xC3C, 0xC3D, 0xC3E, 0xC45, 0xC46, 0xC49, 0xC4A, 0xC4E, 0xC55,
    0xC57, 0xC62, 0xC64, 0xC81, 0xC84, 0xCBC, 0xCBD, 0xCBE, 0xCC5, 0xCC6, 0xCC9,
    0xCCA, 0xCCE, 0xCD5, 0xCD7, 0xCE2, 0xCE4, 0xCF3, 0xCF4, 0xD00, 0xD04, 0xD3B,
    0xD3D, 0xD3E, 0xD45, 0xD46, 0xD49, 0xD4A, 0xD4E, 0xD57, 0xD58, 0xD62, 0xD64,
    0xD81, 0xD84, 0xDCA, 0xDCB, 0xDCF, 0xDD5, 0xDD6, 0xDD7, 0xDD8, 0xDE0, 0xDF2,
    0xDF4, 0xE31, 0xE32, 0xE34, 0xE3B, 0xE47, 0xE4F, 0xEB1, 0xEB2, 0xEB4, 0xEBD,
    0xEC8, 0xECF, 0xF18, 0xF1A, 0xF35, 0xF36, 0xF37, 0xF38, 0xF39, 0xF3A, 0xF3E,
    0xF40, 0xF71, 0xF85, 0xF86, 0xF88, 0xF8D, 0xF98, 0xF99, 0xFBD, 0xFC6, 0xFC7,
    0x102B, 0x103F, 0x1056, 0x105A, 0x105E, 0x1061, 0x1062, 0x1065, 0x1067,
    0x106E, 0x1071, 0x1075, 0x1082, 0x108E, 0x108F, 0x1090, 0x109A, 0x109E,
    0x135D, 0x1360, 0x1712, 0x1716, 0x1732, 0x1735, 0x1752, 0x1754, 0x1772,
    0x1774, 0x17B4, 0x17D4, 0x17DD, 0x17DE, 0x180B, 0x180E, 0x180F, 0x1810,
    0x1885, 0x1887, 0x18A9, 0x18AA, 0x1920, 0x192C, 0x1930, 0x193C, 0x1A17,
    0x1A1C, 0x1A55, 0x1A5F, 0x1A60, 0x1A7D, 0x1A7F, 0x1A80, 0x1AB0, 0x1ACF,
    0x1B00, 0x1B05, 0x1B34, 0x1B45, 0x1B6B, 0x1B74, 0x1B80, 0x1B83, 0x1BA1,
    0x1BAE, 0x1BE6, 0x1BF4, 0x1C24, 0x1C38, 0x1CD0, 0x1CD3, 0x1CD4, 0x1CE9,
    0x1CED, 0x1CEE, 0x1CF4, 0x1CF5, 0x1CF7, 0x1CFA, 0x1DC0, 0x1E00, 0x20D0,
    0x20F1, 0x2CEF, 0x2CF2, 0x2D7F, 0x2D80, 0x2DE0, 0x2E00, 0x302A, 0x3030,
    0x3099, 0x309B, 0xA66F, 0xA673, 0xA674, 0xA67E, 0xA69E, 0xA6A0, 0xA6F0,
    0xA6F2, 0xA802, 0xA803, 0xA806, 0xA807, 0xA80B, 0xA80C, 0xA823, 0xA828,
    0xA82C, 0xA82D, 0xA880, 0xA882, 0xA8B4, 0xA8C6, 0xA8E0, 0xA8F2, 0xA8FF,
    0xA900, 0xA926, 0xA92E, 0xA947, 0xA954, 0xA980, 0xA984, 0xA9B3, 0xA9C1,
    0xA9E5, 0xA9E6, 0xAA29, 0xAA37, 0xAA43, 0xAA44, 0xAA4C, 0xAA4E, 0xAA7B,
    0xAA7E, 0xAAB0, 0xAAB1, 0xAAB2, 0xAAB5, 0xAAB7, 0xAAB9, 0xAABE, 0xAAC0,
    0xAAC1, 0xAAC2, 0xAAEB, 0xAAF0, 0xAAF5, 0xAAF7, 0xABE3, 0xABEB, 0xABEC,
    0xABEE, 0xFB1E, 0xFB1F, 0xFE00, 0xFE10, 0xFE20, 0xFE30, 0x101FD, 0x101FE,
    0x102E0, 0x102E1, 0x10376, 0x1037B, 0x10A01, 0x10A04, 0x10A05, 0x10A07,
    0x10A0C, 0x10A10, 0x10A38, 0x10A3B, 0x10A3F, 0x10A40, 0x10AE5, 0x10AE7,
    0x10D24, 0x10D28, 0x10D69, 0x10D6E, 0x10EAB, 0x10EAD, 0x10EFC, 0x10F00,
    0x10F46, 0x10F51, 0x10F82, 0x10F86, 0x11000, 0x11003, 0x11038, 0x11047,
    0x11070, 0x11071, 0x11073, 0x11075, 0x1107F, 0x11083, 0x110B0, 0x110BB,
    0x110C2, 0x110C3, 0x11100, 0x11103, 0x11127, 0x11135, 0x11145, 0x11147,
    0x11173, 0x11174, 0x11180, 0x11183, 0x111B3, 0x111C1, 0x111C9, 0x111CD,
    0x111CE, 0x111D0, 0x1122C, 0x11238, 0x1123E, 0x1123F, 0x11241, 0x11242,
    0x112DF, 0x112EB, 0x11300, 0x11304, 0x1133B, 0x1133D, 0x1133E, 0x11345,
    0x11347, 0x11349, 0x1134B, 0x1134E, 0x11357, 0x11358, 0x11362, 0x11364,
    0x11366, 0x1136D, 0x11370, 0x11375, 0x113B8, 0x113C1, 0x113C2, 0x113C3,
    0x113C5, 0x113C6, 0x113C7, 0x113CB, 0x113CC, 0x113D1, 0x113D2, 0x113D3,
    0x113E1, 0x113E3, 0x11435, 0x11447, 0x1145E, 0x1145F, 0x114B0, 0x114C4,
    0x115AF, 0x115B6, 0x115B8, 0x115C1, 0x115DC, 0x115DE, 0x11630, 0x11641,
    0x116AB, 0x116B8, 0x1171D, 0x1172C, 0x1182C, 0x1183B, 0x11930, 0x11936,
    0x11937, 0x11939, 0x1193B, 0x1193F, 0x11940, 0x11941, 0x11942, 0x11944,
    0x119D1, 0x119D8, 0x119DA, 0x119E1, 0x119E4, 0x119E5, 0x11A01, 0x11A0B,
    0x11A33, 0x11A3A, 0x11A3B, 0x11A3F, 0x11A47, 0x11A48, 0x11A51, 0x11A5C,
    0x11A8A, 0x11A9A, 0x11C2F, 0x11C37, 0x11C38, 0x11C40, 0x11C92, 0x11CA8,
    0x11CA9, 0x11CB7, 0x11D31, 0x11D37, 0x11D3A, 0x11D3B, 0x11D3C, 0x11D3E,
    0x11D3F, 0x11D46, 0x11D47, 0x11D48, 0x11D8A, 0x11D8F, 0x11D90, 0x11D92,
    0x11D93, 0x11D98, 0x11EF3, 0x11EF7, 0x11F00, 0x11F02, 0x11F03, 0x11F04,
    0x11F34, 0x11F3B, 0x11F3E, 0x11F43, 0x11F5A, 0x11F5B, 0x13440, 0x13441,
    0x13447, 0x13456, 0x1611E, 0x16130, 0x16AF0, 0x16AF5, 0x16B30, 0x16B37,
    0x16F4F, 0x16F50, 0x16F51, 0x16F88, 0x16F8F, 0x16F93, 0x16FE4, 0x16FE5,
    0x16FF0, 0x16FF2, 0x1BC9D, 0x1BC9F, 0x1CF00, 0x1CF2E, 0x1CF30, 0x1CF47,
    0x1D165, 0x1D16A, 0x1D16D, 0x1D173, 0x1D17B, 0x1D183, 0x1D185, 0x1D18C,
    0x1D1AA, 0x1D1AE, 0x1D242, 0x1D245, 0x1DA00, 0x1DA37, 0x1DA3B, 0x1DA6D,
    0x1DA75, 0x1DA76, 0x1DA84, 0x1DA85, 0x1DA9B, 0x1DAA0, 0x1DAA1, 0x1DAB0,
    0x1E000, 0x1E007, 0x1E008, 0x1E019, 0x1E01B, 0x1E022, 0x1E023, 0x1E025,
    0x1E026, 0x1E02B, 0x1E08F, 0x1E090, 0x1E130, 0x1E137, 0x1E2AE, 0x1E2AF,
    0x1E2EC, 0x1E2F0, 0x1E4EC, 0x1E4F0, 0x1E5EE, 0x1E5F0, 0x1E8D0, 0x1E8D7,
    0x1E944, 0x1E94B, 0xE0100, 0xE01F0,
];

#[rustfmt::skip]
static UPPER: [u32; 1308] = [
    0x41, 0x5B, 0xC0, 0xD7, 0xD8, 0xDF, 0x100, 0x101, 0x102, 0x103, 0x104,
    0x105, 0x106, 0x107, 0x108, 0x109, 0x10A, 0x10B, 0x10C, 0x10D, 0x10E, 0x10F,
    0x110, 0x111, 0x112, 0x113, 0x114, 0x115, 0x116, 0x117, 0x118, 0x119, 0x11A,
    0x11B, 0x11C, 0x11D, 0x11E, 0x11F, 0x120, 0x121, 0x122, 0x123, 0x124, 0x125,
    0x126, 0x127, 0x128, 0x129, 0x12A, 0x12B, 0x12C, 0x12D, 0x12E, 0x12F, 0x130,
    0x131, 0x132, 0x133, 0x134, 0x135, 0x136, 0x137, 0x139, 0x13A, 0x13B, 0x13C,
    0x13D, 0x13E, 0x13F, 0x140, 0x141, 0x142, 0x143, 0x144, 0x145, 0x146, 0x147,
    0x148, 0x14A, 0x14B, 0x14C, 0x14D, 0x14E, 0x14F, 0x150, 0x151, 0x152, 0x153,
    0x154, 0x155, 0x156, 0x157, 0x158, 0x159, 0x15A, 0x15B, 0x15C, 0x15D, 0x15E,
    0x15F, 0x160, 0x161, 0x162, 0x163, 0x164, 0x165, 0x166, 0x167, 0x168, 0x169,
    0x16A, 0x16B, 0x16C, 0x16D, 0x16E, 0x16F, 0x170, 0x171, 0x172, 0x173, 0x174,
    0x175, 0x176, 0x177, 0x178, 0x17A, 0x17B, 0x17C, 0x17D, 0x17E, 0x181, 0x183,
    0x184, 0x185, 0x186, 0x188, 0x189, 0x18C, 0x18E, 0x192, 0x193, 0x195, 0x196,
    0x199, 0x19C, 0x19E, 0x19F, 0x1A1, 0x1A2, 0x1A3, 0x1A4, 0x1A5, 0x1A6, 0x1A8,
    0x1A9, 0x1AA, 0x1AC, 0x1AD, 0x1AE, 0x1B0, 0x1B1, 0x1B4, 0x1B5, 0x1B6, 0x1B7,
    0x1B9, 0x1BC, 0x1BD, 0x1C4, 0x1C6, 0x1C7, 0x1C9, 0x1CA, 0x1CC, 0x1CD, 0x1CE,
    0x1CF, 0x1D0, 0x1D1, 0x1D2, 0x1D3, 0x1D4, 0x1D5, 0x1D6, 0x1D7, 0x1D8, 0x1D9,
    0x1DA, 0x1DB, 0x1DC, 0x1DE, 0x1DF, 0x1E0, 0x1E1, 0x1E2, 0x1E3, 0x1E4, 0x1E5,
    0x1E6, 0x1E7, 0x1E8, 0x1E9, 0x1EA, 0x1EB, 0x1EC, 0x1ED, 0x1EE, 0x1EF, 0x1F1,
    0x1F3, 0x1F4, 0x1F5, 0x1F6, 0x1F9, 0x1FA, 0x1FB, 0x1FC, 0x1FD, 0x1FE, 0x1FF,
    0x200, 0x201, 0x202, 0x203, 0x204, 0x205, 0x206, 0x207, 0x208, 0x209, 0x20A,
    0x20B, 0x20C, 0x20D, 0x20E, 0x20F, 0x210, 0x211, 0x212, 0x213, 0x214, 0x215,
    0x216, 0x217, 0x218, 0x219, 0x21A, 0x21B, 0x21C, 0x21D, 0x21E, 0x21F, 0x220,
    0x221, 0x222, 0x223, 0x224, 0x225, 0x226, 0x227, 0x228, 0x229, 0x22A, 0x22B,
    0x22C, 0x22D, 0x22E, 0x22F, 0x230, 0x231, 0x232, 0x233, 0x23A, 0x23C, 0x23D,
    0x23F, 0x241, 0x242, 0x243, 0x247, 0x248, 0x249, 0x24A, 0x24B, 0x24C, 0x24D,
    0x24E, 0x24F, 0x370, 0x371, 0x372, 0x373, 0x376, 0x377, 0x37F, 0x380, 0x386,
    0x387, 0x388, 0x38B, 0x38C, 0x38D, 0x38E, 0x390, 0x391, 0x3A2, 0x3A3, 0x3AC,
    0x3CF, 0x3D0, 0x3D2, 0x3D5, 0x3D8, 0x3D9, 0x3DA, 0x3DB, 0x3DC, 0x3DD, 0x3DE,
    0x3DF, 0x3E0, 0x3E1, 0x3E2, 0x3E3, 0x3E4, 0x3E5, 0x3E6, 0x3E7, 0x3E8, 0x3E9,
    0x3EA, 0x3EB, 0x3EC, 0x3ED, 0x3EE, 0x3EF, 0x3F4, 0x3F5, 0x3F7, 0x3F8, 0x3F9,
    0x3FB, 0x3FD, 0x430, 0x460, 0x461, 0x462, 0x463, 0x464, 0x465, 0x466, 0x467,
    0x468, 0x469, 0x46A, 0x46B, 0x46C, 0x46D, 0x46E, 0x46F, 0x470, 0x471, 0x472,
    0x473, 0x474, 0x475, 0x476, 0x477, 0x478, 0x479, 0x47A, 0x47B, 0x47C, 0x47D,
    0x47E, 0x47F, 0x480, 0x481, 0x48A, 0x48B, 0x48C, 0x48D, 0x48E, 0x48F, 0x490,
    0x491, 0x492, 0x493, 0x494, 0x495, 0x496, 0x497, 0x498, 0x499, 0x49A, 0x49B,
    0x49C, 0x49D, 0x49E, 0x49F, 0x4A0, 0x4A1, 0x4A2, 0x4A3, 0x4A4, 0x4A5, 0x4A6,
    0x4A7, 0x4A8, 0x4A9, 0x4AA, 0x4AB, 0x4AC, 0x4AD, 0x4AE, 0x4AF, 0x4B0, 0x4B1,
    0x4B2, 0x4B3, 0x4B4, 0x4B5, 0x4B6, 0x4B7, 0x4B8, 0x4B9, 0x4BA, 0x4BB, 0x4BC,
    0x4BD, 0x4BE, 0x4BF, 0x4C0, 0x4C2, 0x4C3, 0x4C4, 0x4C5, 0x4C6, 0x4C7, 0x4C8,
    0x4C9, 0x4CA, 0x4CB, 0x4CC, 0x4CD, 0x4CE, 0x4D0, 0x4D1, 0x4D2, 0x4D3, 0x4D4,
    0x4D5, 0x4D6, 0x4D7, 0x4D8, 0x4D9, 0x4DA, 0x4DB, 0x4DC, 0x4DD, 0x4DE, 0x4DF,
    0x4E0, 0x4E1, 0x4E2, 0x4E3, 0x4E4, 0x4E5, 0x4E6, 0x4E7, 0x4E8, 0x4E9, 0x4EA,
    0x4EB, 0x4EC, 0x4ED, 0x4EE, 0x4EF, 0x4F0, 0x4F1, 0x4F2, 0x4F3, 0x4F4, 0x4F5,
    0x4F6, 0x4F7, 0x4F8, 0x4F9, 0x4FA, 0x4FB, 0x4FC, 0x4FD, 0x4FE, 0x4FF, 0x500,
    0x501, 0x502, 0x503, 0x504, 0x505, 0x506, 0x507, 0x508, 0x509, 0x50A, 0x50B,
    0x50C, 0x50D, 0x50E, 0x50F, 0x510, 0x511, 0x512, 0x513, 0x514, 0x515, 0x516,
    0x517, 0x518, 0x519, 0x51A, 0x51B, 0x51C, 0x51D, 0x51E, 0x51F, 0x520, 0x521,
    0x522, 0x523, 0x524, 0x525, 0x526, 0x527, 0x528, 0x529, 0x52A, 0x52B, 0x52C,
    0x52D, 0x52E, 0x52F, 0x531, 0x557, 0x10A0, 0x10C6, 0x10C7, 0x10C8, 0x10CD,
    0x10CE, 0x13A0, 0x13F6, 0x1C89, 0x1C8A, 0x1C90, 0x1CBB, 0x1CBD, 0x1CC0,
    0x1E00, 0x1E01, 0x1E02, 0x1E03, 0x1E04, 0x1E05, 0x1E06, 0x1E07, 0x1E08,
    0x1E09, 0x1E0A, 0x1E0B, 0x1E0C, 0x1E0D, 0x1E0E, 0x1E0F, 0x1E10, 0x1E11,
    0x1E12, 0x1E13, 0x1E14, 0x1E15, 0x1E16, 0x1E17, 0x1E18, 0x1E19, 0x1E1A,
    0x1E1B, 0x1E1C, 0x1E1D, 0x1E1E, 0x1E1F, 0x1E20, 0x1E21, 0x1E22, 0x1E23,
    0x1E24, 0x1E25, 0x1E26, 0x1E27, 0x1E28, 0x1E29, 0x1E2A, 0x1E2B, 0x1E2C,
    0x1E2D, 0x1E2E, 0x1E2F, 0x1E30, 0x1E31, 0x1E32, 0x1E33, 0x1E34, 0x1E35,
    0x1E36, 0x1E37, 0x1E38, 0x1E39, 0x1E3A, 0x1E3B, 0x1E3C, 0x1E3D, 0x1E3E,
    0x1E3F, 0x1E40, 0x1E41, 0x1E42, 0x1E43, 0x1E44, 0x1E45, 0x1E46, 0x1E47,
    0x1E48, 0x1E49, 0x1E4A, 0x1E4B, 0x1E4C, 0x1E4D, 0x1E4E, 0x1E4F, 0x1E50,
    0x1E51, 0x1E52, 0x1E53, 0x1E54, 0x1E55, 0x1E56, 0x1E57, 0x1E58, 0x1E59,
    0x1E5A, 0x1E5B, 0x1E5C, 0x1E5D, 0x1E5E, 0x1E5F, 0x1E60, 0x1E61, 0x1E62,
    0x1E63, 0x1E64, 0x1E65, 0x1E66, 0x1E67, 0x1E68, 0x1E69, 0x1E6A, 0x1E6B,
    0x1E6C, 0x1E6D, 0x1E6E, 0x1E6F, 0x1E70, 0x1E71, 0x1E72, 0x1E73, 0x1E74,
    0x1E75, 0x1E76, 0x1E77, 0x1E78, 0x1E79, 0x1E7A, 0x1E7B, 0x1E7C, 0x1E7D,
    0x1E7E, 0x1E7F, 0x1E80, 0x1E81, 0x1E82, 0x1E83, 0x1E84, 0x1E85, 0x1E86,
    0x1E87, 0x1E88, 0x1E89, 0x1E8A, 0x1E8B, 0x1E8C, 0x1E8D, 0x1E8E, 0x1E8F,
    0x1E90, 0x1E91, 0x1E92, 0x1E93, 0x1E94, 0x1E95, 0x1E9E, 0x1E9F, 0x1EA0,
    0x1EA1, 0x1EA2, 0x1EA3, 0x1EA4, 0x1EA5, 0x1EA6, 0x1EA7, 0x1EA8, 0x1EA9,
    0x1EAA, 0x1EAB, 0x1EAC, 0x1EAD, 0x1EAE, 0x1EAF, 0x1EB0, 0x1EB1, 0x1EB2,
    0x1EB3, 0x1EB4, 0x1EB5, 0x1EB6, 0x1EB7, 0x1EB8, 0x1EB9, 0x1EBA, 0x1EBB,
    0x1EBC, 0x1EBD, 0x1EBE, 0x1EBF, 0x1EC0, 0x1EC1, 0x1EC2, 0x1EC3, 0x1EC4,
    0x1EC5, 0x1EC6, 0x1EC7, 0x1EC8, 0x1EC9, 0x1ECA, 0x1ECB, 0x1ECC, 0x1ECD,
    0x1ECE, 0x1ECF, 0x1ED0, 0x1ED1, 0x1ED2, 0x1ED3, 0x1ED4, 0x1ED5, 0x1ED6,
    0x1ED7, 0x1ED8, 0x1ED9, 0x1EDA, 0x1EDB, 0x1EDC, 0x1EDD, 0x1EDE, 0x1EDF,
    0x1EE0, 0x1EE1, 0x1EE2, 0x1EE3, 0x1EE4, 0x1EE5, 0x1EE6, 0x1EE7, 0x1EE8,
    0x1EE9, 0x1EEA, 0x1EEB, 0x1EEC, 0x1EED, 0x1EEE, 0x1EEF, 0x1EF0, 0x1EF1,
    0x1EF2, 0x1EF3, 0x1EF4, 0x1EF5, 0x1EF6, 0x1EF7, 0x1EF8, 0x1EF9, 0x1EFA,
    0x1EFB, 0x1EFC, 0x1EFD, 0x1EFE, 0x1EFF, 0x1F08, 0x1F10, 0x1F18, 0x1F1E,
    0x1F28, 0x1F30, 0x1F38, 0x1F40, 0x1F48, 0x1F4E, 0x1F59, 0x1F5A, 0x1F5B,
    0x1F5C, 0x1F5D, 0x1F5E, 0x1F5F, 0x1F60, 0x1F68, 0x1F70, 0x1F88, 0x1F90,
    0x1F98, 0x1FA0, 0x1FA8, 0x1FB0, 0x1FB8, 0x1FBD, 0x1FC8, 0x1FCD, 0x1FD8,
    0x1FDC, 0x1FE8, 0x1FED, 0x1FF8, 0x1FFD, 0x2102, 0x2103, 0x2107, 0x2108,
    0x210B, 0x210E, 0x2110, 0x2113, 0x2115, 0x2116, 0x2119, 0x211E, 0x2124,
    0x2125, 0x2126, 0x2127, 0x2128, 0x2129, 0x212A, 0x212E, 0x2130, 0x2134,
    0x213E, 0x2140, 0x2145, 0x2146, 0x2183, 0x2184, 0x2C00, 0x2C30, 0x2C60,
    0x2C61, 0x2C62, 0x2C65, 0x2C67, 0x2C68, 0x2C69, 0x2C6A, 0x2C6B, 0x2C6C,
    0x2C6D, 0x2C71, 0x2C72, 0x2C73, 0x2C75, 0x2C76, 0x2C7E, 0x2C81, 0x2C82,
    0x2C83, 0x2C84, 0x2C85, 0x2C86, 0x2C87, 0x2C88, 0x2C89, 0x2C8A, 0x2C8B,
    0x2C8C, 0x2C8D, 0x2C8E, 0x2C8F, 0x2C90, 0x2C91, 0x2C92, 0x2C93, 0x2C94,
    0x2C95, 0x2C96, 0x2C97, 0x2C98, 0x2C99, 0x2C9A, 0x2C9B, 0x2C9C, 0x2C9D,
    0x2C9E, 0x2C9F, 0x2CA0, 0x2CA1, 0x2CA2, 0x2CA3, 0x2CA4, 0x2CA5, 0x2CA6,
    0x2CA7, 0x2CA8, 0x2CA9, 0x2CAA, 0x2CAB, 0x2CAC, 0x2CAD, 0x2CAE, 0x2CAF,
    0x2CB0, 0x2CB1, 0x2CB2, 0x2CB3, 0x2CB4, 0x2CB5, 0x2CB6, 0x2CB7, 0x2CB8,
    0x2CB9, 0x2CBA, 0x2CBB, 0x2CBC, 0x2CBD, 0x2CBE, 0x2CBF, 0x2CC0, 0x2CC1,
    0x2CC2, 0x2CC3, 0x2CC4, 0x2CC5, 0x2CC6, 0x2CC7, 0x2CC8, 0x2CC9, 0x2CCA,
    0x2CCB, 0x2CCC, 0x2CCD, 0x2CCE, 0x2CCF, 0x2CD0, 0x2CD1, 0x2CD2, 0x2CD3,
    0x2CD4, 0x2CD5, 0x2CD6, 0x2CD7, 0x2CD8, 0x2CD9, 0x2CDA, 0x2CDB, 0x2CDC,
    0x2CDD, 0x2CDE, 0x2CDF, 0x2CE0, 0x2CE1, 0x2CE2, 0x2CE3, 0x2CEB, 0x2CEC,
    0x2CED, 0x2CEE, 0x2CF2, 0x2CF3, 0xA640, 0xA641, 0xA642, 0xA643, 0xA644,
    0xA645, 0xA646, 0xA647, 0xA648, 0xA649, 0xA64A, 0xA64B, 0xA64C, 0xA64D,
    0xA64E, 0xA64F, 0xA650, 0xA651, 0xA652, 0xA653, 0xA654, 0xA655, 0xA656,
    0xA657, 0xA658, 0xA659, 0xA65A, 0xA65B, 0xA65C, 0xA65D, 0xA65E, 0xA65F,
    0xA660, 0xA661, 0xA662, 0xA663, 0xA664, 0xA665, 0xA666, 0xA667, 0xA668,
    0xA669, 0xA66A, 0xA66B, 0xA66C, 0xA66D, 0xA680, 0xA681, 0xA682, 0xA683,
    0xA684, 0xA685, 0xA686, 0xA687, 0xA688, 0xA689, 0xA68A, 0xA68B, 0xA68C,
    0xA68D, 0xA68E, 0xA68F, 0xA690, 0xA691, 0xA692, 0xA693, 0xA694, 0xA695,
    0xA696, 0xA697, 0xA698, 0xA699, 0xA69A, 0xA69B, 0xA722, 0xA723, 0xA724,
    0xA725, 0xA726, 0xA727, 0xA728, 0xA729, 0xA72A, 0xA72B, 0xA72C, 0xA72D,
    0xA72E, 0xA72F, 0xA732, 0xA733, 0xA734, 0xA735, 0xA736, 0xA737, 0xA738,
    0xA739, 0xA73A, 0xA73B, 0xA73C, 0xA73D, 0xA73E, 0xA73F, 0xA740, 0xA741,
    0xA742, 0xA743, 0xA744, 0xA745, 0xA746, 0xA747, 0xA748, 0xA749, 0xA74A,
    0xA74B, 0xA74C, 0xA74D, 0xA74E, 0xA74F, 0xA750, 0xA751, 0xA752, 0xA753,
    0xA754, 0xA755, 0xA756, 0xA757, 0xA758, 0xA759, 0xA75A, 0xA75B, 0xA75C,
    0xA75D, 0xA75E, 0xA75F, 0xA760, 0xA761, 0xA762, 0xA763, 0xA764, 0xA765,
    0xA766, 0xA767, 0xA768, 0xA769, 0xA76A, 0xA76B, 0xA76C, 0xA76D, 0xA76E,
    0xA76F, 0xA779, 0xA77A, 0xA77B, 0xA77C, 0xA77D, 0xA77F, 0xA780, 0xA781,
    0xA782, 0xA783, 0xA784, 0xA785, 0xA786, 0xA787, 0xA78B, 0xA78C, 0xA78D,
    0xA78E, 0xA790, 0xA791, 0xA792, 0xA793, 0xA796, 0xA797, 0xA798, 0xA799,
    0xA79A, 0xA79B, 0xA79C, 0xA79D, 0xA79E, 0xA79F, 0xA7A0, 0xA7A1, 0xA7A2,
    0xA7A3, 0xA7A4, 0xA7A5, 0xA7A6, 0xA7A7, 0xA7A8, 0xA7A9, 0xA7AA, 0xA7AF,
    0xA7B0, 0xA7B5, 0xA7B6, 0xA7B7, 0xA7B8, 0xA7B9, 0xA7BA, 0xA7BB, 0xA7BC,
    0xA7BD, 0xA7BE, 0xA7BF, 0xA7C0, 0xA7C1, 0xA7C2, 0xA7C3, 0xA7C4, 0xA7C8,
    0xA7C9, 0xA7CA, 0xA7CB, 0xA7CD, 0xA7D0, 0xA7D1, 0xA7D6, 0xA7D7, 0xA7D8,
    0xA7D9, 0xA7DA, 0xA7DB, 0xA7DC, 0xA7DD, 0xA7F5, 0xA7F6, 0xFF21, 0xFF3B,
    0x10400, 0x10428, 0x104B0, 0x104D4, 0x10570, 0x1057B, 0x1057C, 0x1058B,
    0x1058C, 0x10593, 0x10594, 0x10596, 0x10C80, 0x10CB3, 0x10D50, 0x10D66,
    0x118A0, 0x118C0, 0x16E40, 0x16E60, 0x1D400, 0x1D41A, 0x1D434, 0x1D44E,
    0x1D468, 0x1D482, 0x1D49C, 0x1D49D, 0x1D49E, 0x1D4A0, 0x1D4A2, 0x1D4A3,
    0x1D4A5, 0x1D4A7, 0x1D4A9, 0x1D4AD, 0x1D4AE, 0x1D4B6, 0x1D4D0, 0x1D4EA,
    0x1D504, 0x1D506, 0x1D507, 0x1D50B, 0x1D50D, 0x1D515, 0x1D516, 0x1D51D,
    0x1D538, 0x1D53A, 0x1D53B, 0x1D53F, 0x1D540, 0x1D545, 0x1D546, 0x1D547,
    0x1D54A, 0x1D551, 0x1D56C, 0x1D586, 0x1D5A0, 0x1D5BA, 0x1D5D4, 0x1D5EE,
    0x1D608, 0x1D622, 0x1D63C, 0x1D656, 0x1D670, 0x1D68A, 0x1D6A8, 0x1D6C1,
    0x1D6E2, 0x1D6FB, 0x1D71C, 0x1D735, 0x1D756, 0x1D76F, 0x1D790, 0x1D7A9,
    0x1D7CA, 0x1D7CB, 0x1E900, 0x1E922,
];

#[rustfmt::skip]
static LOWER: [u32; 1324] = [
    0x61, 0x7B, 0xB5, 0xB6, 0xDF, 0xF7, 0xF8, 0x100, 0x101, 0x102, 0x103, 0x104,
    0x105, 0x106, 0x107, 0x108, 0x109, 0x10A, 0x10B, 0x10C, 0x10D, 0x10E, 0x10F,
    0x110, 0x111, 0x112, 0x113, 0x114, 0x115, 0x116, 0x117, 0x118, 0x119, 0x11A,
    0x11B, 0x11C, 0x11D, 0x11E, 0x11F, 0x120, 0x121, 0x122, 0x123, 0x124, 0x125,
    0x126, 0x127, 0x128, 0x129, 0x12A, 0x12B, 0x12C, 0x12D, 0x12E, 0x12F, 0x130,
    0x131, 0x132, 0x133, 0x134, 0x135, 0x136, 0x137, 0x139, 0x13A, 0x13B, 0x13C,
    0x13D, 0x13E, 0x13F, 0x140, 0x141, 0x142, 0x143, 0x144, 0x145, 0x146, 0x147,
    0x148, 0x14A, 0x14B, 0x14C, 0x14D, 0x14E, 0x14F, 0x150, 0x151, 0x152, 0x153,
    0x154, 0x155, 0x156, 0x157, 0x158, 0x159, 0x15A, 0x15B, 0x15C, 0x15D, 0x15E,
    0x15F, 0x160, 0x161, 0x162, 0x163, 0x164, 0x165, 0x166, 0x167, 0x168, 0x169,
    0x16A, 0x16B, 0x16C, 0x16D, 0x16E, 0x16F, 0x170, 0x171, 0x172, 0x173, 0x174,
    0x175, 0x176, 0x177, 0x178, 0x17A, 0x17B, 0x17C, 0x17D, 0x17E, 0x181, 0x183,
    0x184, 0x185, 0x186, 0x188, 0x189, 0x18C, 0x18E, 0x192, 0x193, 0x195, 0x196,
    0x199, 0x19C, 0x19E, 0x19F, 0x1A1, 0x1A2, 0x1A3, 0x1A4, 0x1A5, 0x1A6, 0x1A8,
    0x1A9, 0x1AA, 0x1AC, 0x1AD, 0x1AE, 0x1B0, 0x1B1, 0x1B4, 0x1B5, 0x1B6, 0x1B7,
    0x1B9, 0x1BB, 0x1BD, 0x1C0, 0x1C6, 0x1C7, 0x1C9, 0x1CA, 0x1CC, 0x1CD, 0x1CE,
    0x1CF, 0x1D0, 0x1D1, 0x1D2, 0x1D3, 0x1D4, 0x1D5, 0x1D6, 0x1D7, 0x1D8, 0x1D9,
    0x1DA, 0x1DB, 0x1DC, 0x1DE, 0x1DF, 0x1E0, 0x1E1, 0x1E2, 0x1E3, 0x1E4, 0x1E5,
    0x1E6, 0x1E7, 0x1E8, 0x1E9, 0x1EA, 0x1EB, 0x1EC, 0x1ED, 0x1EE, 0x1EF, 0x1F1,
    0x1F3, 0x1F4, 0x1F5, 0x1F6, 0x1F9, 0x1FA, 0x1FB, 0x1FC, 0x1FD, 0x1FE, 0x1FF,
    0x200, 0x201, 0x202, 0x203, 0x204, 0x205, 0x206, 0x207, 0x208, 0x209, 0x20A,
    0x20B, 0x20C, 0x20D, 0x20E, 0x20F, 0x210, 0x211, 0x212, 0x213, 0x214, 0x215,
    0x216, 0x217, 0x218, 0x219, 0x21A, 0x21B, 0x21C, 0x21D, 0x21E, 0x21F, 0x220,
    0x221, 0x222, 0x223, 0x224, 0x225, 0x226, 0x227, 0x228, 0x229, 0x22A, 0x22B,
    0x22C, 0x22D, 0x22E, 0x22F, 0x230, 0x231, 0x232, 0x233, 0x23A, 0x23C, 0x23D,
    0x23F, 0x241, 0x242, 0x243, 0x247, 0x248, 0x249, 0x24A, 0x24B, 0x24C, 0x24D,
    0x24E, 0x24F, 0x294, 0x295, 0x2B0, 0x371, 0x372, 0x373, 0x374, 0x377, 0x378,
    0x37B, 0x37E, 0x390, 0x391, 0x3AC, 0x3CF, 0x3D0, 0x3D2, 0x3D5, 0x3D8, 0x3D9,
    0x3DA, 0x3DB, 0x3DC, 0x3DD, 0x3DE, 0x3DF, 0x3E0, 0x3E1, 0x3E2, 0x3E3, 0x3E4,
    0x3E5, 0x3E6, 0x3E7, 0x3E8, 0x3E9, 0x3EA, 0x3EB, 0x3EC, 0x3ED, 0x3EE, 0x3EF,
    0x3F4, 0x3F5, 0x3F6, 0x3F8, 0x3F9, 0x3FB, 0x3FD, 0x430, 0x460, 0x461, 0x462,
    0x463, 0x464, 0x465, 0x466, 0x467, 0x468, 0x469, 0x46A, 0x46B, 0x46C, 0x46D,
    0x46E, 0x46F, 0x470, 0x471, 0x472, 0x473, 0x474, 0x475, 0x476, 0x477, 0x478,
    0x479, 0x47A, 0x47B, 0x47C, 0x47D, 0x47E, 0x47F, 0x480, 0x481, 0x482, 0x48B,
    0x48C, 0x48D, 0x48E, 0x48F, 0x490, 0x491, 0x492, 0x493, 0x494, 0x495, 0x496,
    0x497, 0x498, 0x499, 0x49A, 0x49B, 0x49C, 0x49D, 0x49E, 0x49F, 0x4A0, 0x4A1,
    0x4A2, 0x4A3, 0x4A4, 0x4A5, 0x4A6, 0x4A7, 0x4A8, 0x4A9, 0x4AA, 0x4AB, 0x4AC,
    0x4AD, 0x4AE, 0x4AF, 0x4B0, 0x4B1, 0x4B2, 0x4B3, 0x4B4, 0x4B5, 0x4B6, 0x4B7,
    0x4B8, 0x4B9, 0x4BA, 0x4BB, 0x4BC, 0x4BD, 0x4BE, 0x4BF, 0x4C0, 0x4C2, 0x4C3,
    0x4C4, 0x4C5, 0x4C6, 0x4C7, 0x4C8, 0x4C9, 0x4CA, 0x4CB, 0x4CC, 0x4CD, 0x4CE,
    0x4D0, 0x4D1, 0x4D2, 0x4D3, 0x4D4, 0x4D5, 0x4D6, 0x4D7, 0x4D8, 0x4D9, 0x4DA,
    0x4DB, 0x4DC, 0x4DD, 0x4DE, 0x4DF, 0x4E0, 0x4E1, 0x4E2, 0x4E3, 0x4E4, 0x4E5,
    0x4E6, 0x4E7, 0x4E8, 0x4E9, 0x4EA, 0x4EB, 0x4EC, 0x4ED, 0x4EE, 0x4EF, 0x4F0,
    0x4F1, 0x4F2, 0x4F3, 0x4F4, 0x4F5, 0x4F6, 0x4F7, 0x4F8, 0x4F9, 0x4FA, 0x4FB,
    0x4FC, 0x4FD, 0x4FE, 0x4FF, 0x500, 0x501, 0x502, 0x503, 0x504, 0x505, 0x506,
    0x507, 0x508, 0x509, 0x50A, 0x50B, 0x50C, 0x50D, 0x50E, 0x50F, 0x510, 0x511,
    0x512, 0x513, 0x514, 0x515, 0x516, 0x517, 0x518, 0x519, 0x51A, 0x51B, 0x51C,
    0x51D, 0x51E, 0x51F, 0x520, 0x521, 0x522, 0x523, 0x524, 0x525, 0x526, 0x527,
    0x528, 0x529, 0x52A, 0x52B, 0x52C, 0x52D, 0x52E, 0x52F, 0x530, 0x560, 0x589,
    0x10D0, 0x10FB, 0x10FD, 0x1100, 0x13F8, 0x13FE, 0x1C80, 0x1C89, 0x1C8A,
    0x1C8B, 0x1D00, 0x1D2C, 0x1D6B, 0x1D78, 0x1D79, 0x1D9B, 0x1E01, 0x1E02,
    0x1E03, 0x1E04, 0x1E05, 0x1E06, 0x1E07, 0x1E08, 0x1E09, 0x1E0A, 0x1E0B,
    0x1E0C, 0x1E0D, 0x1E0E, 0x1E0F, 0x1E10, 0x1E11, 0x1E12, 0x1E13, 0x1E14,
    0x1E15, 0x1E16, 0x1E17, 0x1E18, 0x1E19, 0x1E1A, 0x1E1B, 0x1E1C, 0x1E1D,
    0x1E1E, 0x1E1F, 0x1E20, 0x1E21, 0x1E22, 0x1E23, 0x1E24, 0x1E25, 0x1E26,
    0x1E27, 0x1E28, 0x1E29, 0x1E2A, 0x1E2B, 0x1E2C, 0x1E2D, 0x1E2E, 0x1E2F,
    0x1E30, 0x1E31, 0x1E32, 0x1E33, 0x1E34, 0x1E35, 0x1E36, 0x1E37, 0x1E38,
    0x1E39, 0x1E3A, 0x1E3B, 0x1E3C, 0x1E3D, 0x1E3E, 0x1E3F, 0x1E40, 0x1E41,
    0x1E42, 0x1E43, 0x1E44, 0x1E45, 0x1E46, 0x1E47, 0x1E48, 0x1E49, 0x1E4A,
    0x1E4B, 0x1E4C, 0x1E4D, 0x1E4E, 0x1E4F, 0x1E50, 0x1E51, 0x1E52, 0x1E53,
    0x1E54, 0x1E55, 0x1E56, 0x1E57, 0x1E58, 0x1E59, 0x1E5A, 0x1E5B, 0x1E5C,
    0x1E5D, 0x1E5E, 0x1E5F, 0x1E60, 0x1E61, 0x1E62, 0x1E63, 0x1E64, 0x1E65,
    0x1E66, 0x1E67, 0x1E68, 0x1E69, 0x1E6A, 0x1E6B, 0x1E6C, 0x1E6D, 0x1E6E,
    0x1E6F, 0x1E70, 0x1E71, 0x1E72, 0x1E73, 0x1E74, 0x1E75, 0x1E76, 0x1E77,
    0x1E78, 0x1E79, 0x1E7A, 0x1E7B, 0x1E7C, 0x1E7D, 0x1E7E, 0x1E7F, 0x1E80,
    0x1E81, 0x1E82, 0x1E83, 0x1E84, 0x1E85, 0x1E86, 0x1E87, 0x1E88, 0x1E89,
    0x1E8A, 0x1E8B, 0x1E8C, 0x1E8D, 0x1E8E, 0x1E8F, 0x1E90, 0x1E91, 0x1E92,
    0x1E93, 0x1E94, 0x1E95, 0x1E9E, 0x1E9F, 0x1EA0, 0x1EA1, 0x1EA2, 0x1EA3,
    0x1EA4, 0x1EA5, 0x1EA6, 0x1EA7, 0x1EA8, 0x1EA9, 0x1EAA, 0x1EAB, 0x1EAC,
    0x1EAD, 0x1EAE, 0x1EAF, 0x1EB0, 0x1EB1, 0x1EB2, 0x1EB3, 0x1EB4, 0x1EB5,
    0x1EB6, 0x1EB7, 0x1EB8, 0x1EB9, 0x1EBA, 0x1EBB, 0x1EBC, 0x1EBD, 0x1EBE,
    0x1EBF, 0x1EC0, 0x1EC1, 0x1EC2, 0x1EC3, 0x1EC4, 0x1EC5, 0x1EC6, 0x1EC7,
    0x1EC8, 0x1EC9, 0x1ECA, 0x1ECB, 0x1ECC, 0x1ECD, 0x1ECE, 0x1ECF, 0x1ED0,
    0x1ED1, 0x1ED2, 0x1ED3, 0x1ED4, 0x1ED5, 0x1ED6, 0x1ED7, 0x1ED8, 0x1ED9,
    0x1EDA, 0x1EDB, 0x1EDC, 0x1EDD, 0x1EDE, 0x1EDF, 0x1EE0, 0x1EE1, 0x1EE2,
    0x1EE3, 0x1EE4, 0x1EE5, 0x1EE6, 0x1EE7, 0x1EE8, 0x1EE9, 0x1EEA, 0x1EEB,
    0x1EEC, 0x1EED, 0x1EEE, 0x1EEF, 0x1EF0, 0x1EF1, 0x1EF2, 0x1EF3, 0x1EF4,
    0x1EF5, 0x1EF6, 0x1EF7, 0x1EF8, 0x1EF9, 0x1EFA, 0x1EFB, 0x1EFC, 0x1EFD,
    0x1EFE, 0x1EFF, 0x1F08, 0x1F10, 0x1F16, 0x1F20, 0x1F28, 0x1F30, 0x1F38,
    0x1F40, 0x1F46, 0x1F50, 0x1F58, 0x1F60, 0x1F68, 0x1F70, 0x1F7E, 0x1F80,
    0x1F88, 0x1F90, 0x1F98, 0x1FA0, 0x1FA8, 0x1FB0, 0x1FB5, 0x1FB6, 0x1FB8,
    0x1FBE, 0x1FBF, 0x1FC2, 0x1FC5, 0x1FC6, 0x1FC8, 0x1FD0, 0x1FD4, 0x1FD6,
    0x1FD8, 0x1FE0, 0x1FE8, 0x1FF2, 0x1FF5, 0x1FF6, 0x1FF8, 0x210A, 0x210B,
    0x210E, 0x2110, 0x2113, 0x2114, 0x212F, 0x2130, 0x2134, 0x2135, 0x2139,
    0x213A, 0x213C, 0x213E, 0x2146, 0x214A, 0x214E, 0x214F, 0x2184, 0x2185,
    0x2C30, 0x2C60, 0x2C61, 0x2C62, 0x2C65, 0x2C67, 0x2C68, 0x2C69, 0x2C6A,
    0x2C6B, 0x2C6C, 0x2C6D, 0x2C71, 0x2C72, 0x2C73, 0x2C75, 0x2C76, 0x2C7C,
    0x2C81, 0x2C82, 0x2C83, 0x2C84, 0x2C85, 0x2C86, 0x2C87, 0x2C88, 0x2C89,
    0x2C8A, 0x2C8B, 0x2C8C, 0x2C8D, 0x2C8E, 0x2C8F, 0x2C90, 0x2C91, 0x2C92,
    0x2C93, 0x2C94, 0x2C95, 0x2C96, 0x2C97, 0x2C98, 0x2C99, 0x2C9A, 0x2C9B,
    0x2C9C, 0x2C9D, 0x2C9E, 0x2C9F, 0x2CA0, 0x2CA1, 0x2CA2, 0x2CA3, 0x2CA4,
    0x2CA5, 0x2CA6, 0x2CA7, 0x2CA8, 0x2CA9, 0x2CAA, 0x2CAB, 0x2CAC, 0x2CAD,
    0x2CAE, 0x2CAF, 0x2CB0, 0x2CB1, 0x2CB2, 0x2CB3, 0x2CB4, 0x2CB5, 0x2CB6,
    0x2CB7, 0x2CB8, 0x2CB9, 0x2CBA, 0x2CBB, 0x2CBC, 0x2CBD, 0x2CBE, 0x2CBF,
    0x2CC0, 0x2CC1, 0x2CC2, 0x2CC3, 0x2CC4, 0x2CC5, 0x2CC6, 0x2CC7, 0x2CC8,
    0x2CC9, 0x2CCA, 0x2CCB, 0x2CCC, 0x2CCD, 0x2CCE, 0x2CCF, 0x2CD0, 0x2CD1,
    0x2CD2, 0x2CD3, 0x2CD4, 0x2CD5, 0x2CD6, 0x2CD7, 0x2CD8, 0x2CD9, 0x2CDA,
    0x2CDB, 0x2CDC, 0x2CDD, 0x2CDE, 0x2CDF, 0x2CE0, 0x2CE1, 0x2CE2, 0x2CE3,
    0x2CE5, 0x2CEC, 0x2CED, 0x2CEE, 0x2CEF, 0x2CF3, 0x2CF4, 0x2D00, 0x2D26,
    0x2D27, 0x2D28, 0x2D2D, 0x2D2E, 0xA641, 0xA642, 0xA643, 0xA644, 0xA645,
    0xA646, 0xA647, 0xA648, 0xA649, 0xA64A, 0xA64B, 0xA64C, 0xA64D, 0xA64E,
    0xA64F, 0xA650, 0xA651, 0xA652, 0xA653, 0xA654, 0xA655, 0xA656, 0xA657,
    0xA658, 0xA659, 0xA65A, 0xA65B, 0xA65C, 0xA65D, 0xA65E, 0xA65F, 0xA660,
    0xA661, 0xA662, 0xA663, 0xA664, 0xA665, 0xA666, 0xA667, 0xA668, 0xA669,
    0xA66A, 0xA66B, 0xA66C, 0xA66D, 0xA66E, 0xA681, 0xA682, 0xA683, 0xA684,
    0xA685, 0xA686, 0xA687, 0xA688, 0xA689, 0xA68A, 0xA68B, 0xA68C, 0xA68D,
    0xA68E, 0xA68F, 0xA690, 0xA691, 0xA692, 0xA693, 0xA694, 0xA695, 0xA696,
    0xA697, 0xA698, 0xA699, 0xA69A, 0xA69B, 0xA69C, 0xA723, 0xA724, 0xA725,
    0xA726, 0xA727, 0xA728, 0xA729, 0xA72A, 0xA72B, 0xA72C, 0xA72D, 0xA72E,
    0xA72F, 0xA732, 0xA733, 0xA734, 0xA735, 0xA736, 0xA737, 0xA738, 0xA739,
    0xA73A, 0xA73B, 0xA73C, 0xA73D, 0xA73E, 0xA73F, 0xA740, 0xA741, 0xA742,
    0xA743, 0xA744, 0xA745, 0xA746, 0xA747, 0xA748, 0xA749, 0xA74A, 0xA74B,
    0xA74C, 0xA74D, 0xA74E, 0xA74F, 0xA750, 0xA751, 0xA752, 0xA753, 0xA754,
    0xA755, 0xA756, 0xA757, 0xA758, 0xA759, 0xA75A, 0xA75B, 0xA75C, 0xA75D,
    0xA75E, 0xA75F, 0xA760, 0xA761, 0xA762, 0xA763, 0xA764, 0xA765, 0xA766,
    0xA767, 0xA768, 0xA769, 0xA76A, 0xA76B, 0xA76C, 0xA76D, 0xA76E, 0xA76F,
    0xA770, 0xA771, 0xA779, 0xA77A, 0xA77B, 0xA77C, 0xA77D, 0xA77F, 0xA780,
    0xA781, 0xA782, 0xA783, 0xA784, 0xA785, 0xA786, 0xA787, 0xA788, 0xA78C,
    0xA78D, 0xA78E, 0xA78F, 0xA791, 0xA792, 0xA793, 0xA796, 0xA797, 0xA798,
    0xA799, 0xA79A, 0xA79B, 0xA79C, 0xA79D, 0xA79E, 0xA79F, 0xA7A0, 0xA7A1,
    0xA7A2, 0xA7A3, 0xA7A4, 0xA7A5, 0xA7A6, 0xA7A7, 0xA7A8, 0xA7A9, 0xA7AA,
    0xA7AF, 0xA7B0, 0xA7B5, 0xA7B6, 0xA7B7, 0xA7B8, 0xA7B9, 0xA7BA, 0xA7BB,
    0xA7BC, 0xA7BD, 0xA7BE, 0xA7BF, 0xA7C0, 0xA7C1, 0xA7C2, 0xA7C3, 0xA7C4,
    0xA7C8, 0xA7C9, 0xA7CA, 0xA7CB, 0xA7CD, 0xA7CE, 0xA7D1, 0xA7D2, 0xA7D3,
    0xA7D4, 0xA7D5, 0xA7D6, 0xA7D7, 0xA7D8, 0xA7D9, 0xA7DA, 0xA7DB, 0xA7DC,
    0xA7F6, 0xA7F7, 0xA7FA, 0xA7FB, 0xAB30, 0xAB5B, 0xAB60, 0xAB69, 0xAB70,
    0xABC0, 0xFB00, 0xFB07, 0xFB13, 0xFB18, 0xFF41, 0xFF5B, 0x10428, 0x10450,
    0x104D8, 0x104FC, 0x10597, 0x105A2, 0x105A3, 0x105B2, 0x105B3, 0x105BA,
    0x105BB, 0x105BD, 0x10CC0, 0x10CF3, 0x10D70, 0x10D86, 0x118C0, 0x118E0,
    0x16E60, 0x16E80, 0x1D41A, 0x1D434, 0x1D44E, 0x1D455, 0x1D456, 0x1D468,
    0x1D482, 0x1D49C, 0x1D4B6, 0x1D4BA, 0x1D4BB, 0x1D4BC, 0x1D4BD, 0x1D4C4,
    0x1D4C5, 0x1D4D0, 0x1D4EA, 0x1D504, 0x1D51E, 0x1D538, 0x1D552, 0x1D56C,
    0x1D586, 0x1D5A0, 0x1D5BA, 0x1D5D4, 0x1D5EE, 0x1D608, 0x1D622, 0x1D63C,
    0x1D656, 0x1D670, 0x1D68A, 0x1D6A6, 0x1D6C2, 0x1D6DB, 0x1D6DC, 0x1D6E2,
    0x1D6FC, 0x1D715, 0x1D716, 0x1D71C, 0x1D736, 0x1D74F, 0x1D750, 0x1D756,
    0x1D770, 0x1D789, 0x1D78A, 0x1D790, 0x1D7AA, 0x1D7C3, 0x1D7C4, 0x1D7CA,
    0x1D7CB, 0x1D7CC, 0x1DF00, 0x1DF0A, 0x1DF0B, 0x1DF1F, 0x1DF25, 0x1DF2B,
    0x1E922, 0x1E944,
];
#[rustfmt::skip]
static SIGNS: [u32; 698] = [
    0x21, 0x30, 0x3A, 0x41, 0x5B, 0x61, 0x7B, 0x7F, 0xA1, 0xAA, 0xAB, 0xAD,
    0xAE, 0xB2, 0xB4, 0xB5, 0xB6, 0xB9, 0xBB, 0xBC, 0xBF, 0xC0, 0xD7, 0xD8,
    0xF7, 0xF8, 0x2C2, 0x2C6, 0x2D2, 0x2E0, 0x2E5, 0x2EC, 0x2ED, 0x2EE, 0x2EF,
    0x300, 0x375, 0x376, 0x37E, 0x37F, 0x384, 0x386, 0x387, 0x388, 0x3F6, 0x3F7,
    0x482, 0x483, 0x55A, 0x560, 0x589, 0x58B, 0x58D, 0x590, 0x5BE, 0x5BF, 0x5C0,
    0x5C1, 0x5C3, 0x5C4, 0x5C6, 0x5C7, 0x5F3, 0x5F5, 0x606, 0x610, 0x61B, 0x61C,
    0x61D, 0x620, 0x66A, 0x66E, 0x6D4, 0x6D5, 0x6DE, 0x6DF, 0x6E9, 0x6EA, 0x6FD,
    0x6FF, 0x700, 0x70E, 0x7F6, 0x7FA, 0x7FE, 0x800, 0x830, 0x83F, 0x85E, 0x85F,
    0x888, 0x889, 0x964, 0x966, 0x970, 0x971, 0x9F2, 0x9F4, 0x9FA, 0x9FC, 0x9FD,
    0x9FE, 0xA76, 0xA77, 0xAF0, 0xAF2, 0xB70, 0xB71, 0xBF3, 0xBFB, 0xC77, 0xC78,
    0xC7F, 0xC80, 0xC84, 0xC85, 0xD4F, 0xD50, 0xD79, 0xD7A, 0xDF4, 0xDF5, 0xE3F,
    0xE40, 0xE4F, 0xE50, 0xE5A, 0xE5C, 0xF01, 0xF18, 0xF1A, 0xF20, 0xF34, 0xF35,
    0xF36, 0xF37, 0xF38, 0xF39, 0xF3A, 0xF3E, 0xF85, 0xF86, 0xFBE, 0xFC6, 0xFC7,
    0xFCD, 0xFCE, 0xFDB, 0x104A, 0x1050, 0x109E, 0x10A0, 0x10FB, 0x10FC, 0x1360,
    0x1369, 0x1390, 0x139A, 0x1400, 0x1401, 0x166D, 0x166F, 0x169B, 0x169D,
    0x16EB, 0x16EE, 0x1735, 0x1737, 0x17D4, 0x17D7, 0x17D8, 0x17DC, 0x1800,
    0x180B, 0x1940, 0x1941, 0x1944, 0x1946, 0x19DE, 0x1A00, 0x1A1E, 0x1A20,
    0x1AA0, 0x1AA7, 0x1AA8, 0x1AAE, 0x1B4E, 0x1B50, 0x1B5A, 0x1B6B, 0x1B74,
    0x1B80, 0x1BFC, 0x1C00, 0x1C3B, 0x1C40, 0x1C7E, 0x1C80, 0x1CC0, 0x1CC8,
    0x1CD3, 0x1CD4, 0x1FBD, 0x1FBE, 0x1FBF, 0x1FC2, 0x1FCD, 0x1FD0, 0x1FDD,
    0x1FE0, 0x1FED, 0x1FF0, 0x1FFD, 0x1FFF, 0x2010, 0x2028, 0x2030, 0x205F,
    0x207A, 0x207F, 0x208A, 0x208F, 0x20A0, 0x20C1, 0x2100, 0x2102, 0x2103,
    0x2107, 0x2108, 0x210A, 0x2114, 0x2115, 0x2116, 0x2119, 0x211E, 0x2124,
    0x2125, 0x2126, 0x2127, 0x2128, 0x2129, 0x212A, 0x212E, 0x212F, 0x213A,
    0x213C, 0x2140, 0x2145, 0x214A, 0x214E, 0x214F, 0x2150, 0x218A, 0x218C,
    0x2190, 0x242A, 0x2440, 0x244B, 0x249C, 0x24EA, 0x2500, 0x2776, 0x2794,
    0x2B74, 0x2B76, 0x2B96, 0x2B97, 0x2C00, 0x2CE5, 0x2CEB, 0x2CF9, 0x2CFD,
    0x2CFE, 0x2D00, 0x2D70, 0x2D71, 0x2E00, 0x2E2F, 0x2E30, 0x2E5E, 0x2E80,
    0x2E9A, 0x2E9B, 0x2EF4, 0x2F00, 0x2FD6, 0x2FF0, 0x3000, 0x3001, 0x3005,
    0x3008, 0x3021, 0x3030, 0x3031, 0x3036, 0x3038, 0x303D, 0x3040, 0x309B,
    0x309D, 0x30A0, 0x30A1, 0x30FB, 0x30FC, 0x3190, 0x3192, 0x3196, 0x31A0,
    0x31C0, 0x31E6, 0x31EF, 0x31F0, 0x3200, 0x321F, 0x322A, 0x3248, 0x3250,
    0x3251, 0x3260, 0x3280, 0x328A, 0x32B1, 0x32C0, 0x3400, 0x4DC0, 0x4E00,
    0xA490, 0xA4C7, 0xA4FE, 0xA500, 0xA60D, 0xA610, 0xA673, 0xA674, 0xA67E,
    0xA67F, 0xA6F2, 0xA6F8, 0xA700, 0xA717, 0xA720, 0xA722, 0xA789, 0xA78B,
    0xA828, 0xA82C, 0xA836, 0xA83A, 0xA874, 0xA878, 0xA8CE, 0xA8D0, 0xA8F8,
    0xA8FB, 0xA8FC, 0xA8FD, 0xA92E, 0xA930, 0xA95F, 0xA960, 0xA9C1, 0xA9CE,
    0xA9DE, 0xA9E0, 0xAA5C, 0xAA60, 0xAA77, 0xAA7A, 0xAADE, 0xAAE0, 0xAAF0,
    0xAAF2, 0xAB5B, 0xAB5C, 0xAB6A, 0xAB6C, 0xABEB, 0xABEC, 0xFB29, 0xFB2A,
    0xFBB2, 0xFBC3, 0xFD3E, 0xFD50, 0xFDCF, 0xFDD0, 0xFDFC, 0xFE00, 0xFE10,
    0xFE1A, 0xFE30, 0xFE53, 0xFE54, 0xFE67, 0xFE68, 0xFE6C, 0xFF01, 0xFF10,
    0xFF1A, 0xFF21, 0xFF3B, 0xFF41, 0xFF5B, 0xFF66, 0xFFE0, 0xFFE7, 0xFFE8,
    0xFFEF, 0xFFFC, 0xFFFE, 0x10100, 0x10103, 0x10137, 0x10140, 0x10179,
    0x1018A, 0x1018C, 0x1018F, 0x10190, 0x1019D, 0x101A0, 0x101A1, 0x101D0,
    0x101FD, 0x1039F, 0x103A0, 0x103D0, 0x103D1, 0x1056F, 0x10570, 0x10857,
    0x10858, 0x10877, 0x10879, 0x1091F, 0x10920, 0x1093F, 0x10940, 0x10A50,
    0x10A59, 0x10A7F, 0x10A80, 0x10AC8, 0x10AC9, 0x10AF0, 0x10AF7, 0x10B39,
    0x10B40, 0x10B99, 0x10B9D, 0x10D6E, 0x10D6F, 0x10D8E, 0x10D90, 0x10EAD,
    0x10EAE, 0x10F55, 0x10F5A, 0x10F86, 0x10F8A, 0x11047, 0x1104E, 0x110BB,
    0x110BD, 0x110BE, 0x110C2, 0x11140, 0x11144, 0x11174, 0x11176, 0x111C5,
    0x111C9, 0x111CD, 0x111CE, 0x111DB, 0x111DC, 0x111DD, 0x111E0, 0x11238,
    0x1123E, 0x112A9, 0x112AA, 0x113D4, 0x113D6, 0x113D7, 0x113D9, 0x1144B,
    0x11450, 0x1145A, 0x1145C, 0x1145D, 0x1145E, 0x114C6, 0x114C7, 0x115C1,
    0x115D8, 0x11641, 0x11644, 0x11660, 0x1166D, 0x116B9, 0x116BA, 0x1173C,
    0x11740, 0x1183B, 0x1183C, 0x11944, 0x11947, 0x119E2, 0x119E3, 0x11A3F,
    0x11A47, 0x11A9A, 0x11A9D, 0x11A9E, 0x11AA3, 0x11B00, 0x11B0A, 0x11BE1,
    0x11BE2, 0x11C41, 0x11C46, 0x11C70, 0x11C72, 0x11EF7, 0x11EF9, 0x11F43,
    0x11F50, 0x11FD5, 0x11FF2, 0x11FFF, 0x12000, 0x12470, 0x12475, 0x12FF1,
    0x12FF3, 0x16A6E, 0x16A70, 0x16AF5, 0x16AF6, 0x16B37, 0x16B40, 0x16B44,
    0x16B46, 0x16D6D, 0x16D70, 0x16E97, 0x16E9B, 0x16FE2, 0x16FE3, 0x1BC9C,
    0x1BC9D, 0x1BC9F, 0x1BCA0, 0x1CC00, 0x1CCF0, 0x1CD00, 0x1CEB4, 0x1CF50,
    0x1CFC4, 0x1D000, 0x1D0F6, 0x1D100, 0x1D127, 0x1D129, 0x1D165, 0x1D16A,
    0x1D16D, 0x1D183, 0x1D185, 0x1D18C, 0x1D1AA, 0x1D1AE, 0x1D1EB, 0x1D200,
    0x1D242, 0x1D245, 0x1D246, 0x1D300, 0x1D357, 0x1D6C1, 0x1D6C2, 0x1D6DB,
    0x1D6DC, 0x1D6FB, 0x1D6FC, 0x1D715, 0x1D716, 0x1D735, 0x1D736, 0x1D74F,
    0x1D750, 0x1D76F, 0x1D770, 0x1D789, 0x1D78A, 0x1D7A9, 0x1D7AA, 0x1D7C3,
    0x1D7C4, 0x1D800, 0x1DA00, 0x1DA37, 0x1DA3B, 0x1DA6D, 0x1DA75, 0x1DA76,
    0x1DA84, 0x1DA85, 0x1DA8C, 0x1E14F, 0x1E150, 0x1E2FF, 0x1E300, 0x1E5FF,
    0x1E600, 0x1E95E, 0x1E960, 0x1ECAC, 0x1ECAD, 0x1ECB0, 0x1ECB1, 0x1ED2E,
    0x1ED2F, 0x1EEF0, 0x1EEF2, 0x1F000, 0x1F02C, 0x1F030, 0x1F094, 0x1F0A0,
    0x1F0AF, 0x1F0B1, 0x1F0C0, 0x1F0C1, 0x1F0D0, 0x1F0D1, 0x1F0F6, 0x1F10D,
    0x1F1AE, 0x1F1E6, 0x1F203, 0x1F210, 0x1F23C, 0x1F240, 0x1F249, 0x1F250,
    0x1F252, 0x1F260, 0x1F266, 0x1F300, 0x1F6D8, 0x1F6DC, 0x1F6ED, 0x1F6F0,
    0x1F6FD, 0x1F700, 0x1F777, 0x1F77B, 0x1F7DA, 0x1F7E0, 0x1F7EC, 0x1F7F0,
    0x1F7F1, 0x1F800, 0x1F80C, 0x1F810, 0x1F848, 0x1F850, 0x1F85A, 0x1F860,
    0x1F888, 0x1F890, 0x1F8AE, 0x1F8B0, 0x1F8BC, 0x1F8C0, 0x1F8C2, 0x1F900,
    0x1FA54, 0x1FA60, 0x1FA6E, 0x1FA70, 0x1FA7D, 0x1FA80, 0x1FA8A, 0x1FA8F,
    0x1FAC7, 0x1FACE, 0x1FADD, 0x1FADF, 0x1FAEA, 0x1FAF0, 0x1FAF9, 0x1FB00,
    0x1FB93, 0x1FB94, 0x1FBF0,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::quote;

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
        assert_eq!((tk.len(), tk.start, &tk.stops[..]), (5, 4, &[4][..]));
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
                let (word, r) = rest.split_at(qwen2_word_len(rest, 1, false));
                words.push(word);
                rest = r;
            }
            assert_eq!(words, *want, "{text:?}");
        }
    }

    #[test]
    fn splits_numbers_as_llama3s_pattern_does() {
        // The words that tokenizers 0.23 gives with Llama 3's pattern.
        let cases: &[(&str, &[&str])] = &[
            ("abc12345 4.5", &["abc", "123", "45", " ", "4", ".", "5"]),
            ("1234567", &["123", "456", "7"]),
            (
                "x\u{2167}\u{bd}9\u{661}y",
                &["x", "\u{2167}\u{bd}9", "\u{661}", "y"],
            ),
            (
                "don't WE'LL 12'S",
                &["don", "'t", " WE", "'LL", " ", "12", "'S"],
            ),
            ("a\n\n 1000000", &["a", "\n\n", " ", "100", "000", "0"]),
        ];
        for (text, want) in cases {
            let mut words = Vec::new();
            let mut rest = *text;
            while !rest.is_empty() {
                let (word, r) = rest.split_at(qwen2_word_len(rest, 3, false));
                words.push(word);
                rest = r;
            }
            assert_eq!(words, *want, "{text:?}");
        }
    }

    #[test]
    fn splits_case_as_muse_glimmers_pattern_does() {
        // The words that tokenizers 0.23 gives with Muse Glimmer's pattern.
        let cases: &[(&str, &[&str])] = &[
            (
                "getHTTPResponse fooBar",
                &["get", "HTTPResponse", " foo", "Bar"],
            ),
            (
                "HELLO World's WE'LL don't 12'S",
                &["HELLO", " World's", " WE'LL", " don't", " ", "12", "'S"],
            ),
            (
                "a\u{301}B \u{301}AB .\u{301}x ..\u{301}",
                &[
                    "a\u{301}",
                    "B",
                    " \u{301}",
                    "AB",
                    " .\u{301}",
                    "x",
                    " ..\u{301}",
                ],
            ),
            (
                "\u{4e2d}\u{6587}ABc\u{4e2d}AB",
                &["\u{4e2d}\u{6587}ABc\u{4e2d}", "AB"],
            ),
            (
                "\u{1c5}a \u{2b0}B\u{2b0}",
                &["\u{1c5}a", " \u{2b0}B\u{2b0}"],
            ),
            ("Abc12345 4.5", &["Abc", "123", "45", " ", "4", ".", "5"]),
            (
                "x // y\n/\n a/b\n",
                &["x", " //", " y", "\n", "/\n", " a", "/b", "\n"],
            ),
            (
                "  two\t\tTabs \n\n  end  ",
                &[" ", " two", "\t", "\tTabs", " \n\n", " ", " end", "  "],
            ),
            (
                "\u{c9}COLE \u{c9}cole \u{1e9e}\u{df}",
                &["\u{c9}COLE", " \u{c9}cole", " \u{1e9e}\u{df}"],
            ),
            (
                "'s'T 'round \u{2167}\u{bd}9\u{661}y",
                &[
                    "'s'T",
                    " '",
                    "round",
                    " ",
                    "\u{2167}\u{bd}9",
                    "\u{661}",
                    "y",
                ],
            ),
            ("A", &["A"]),
            ("\u{301}", &["\u{301}"]),
            ("-A -a -\u{301}B", &["-A", " -", "a", " -\u{301}", "B"]),
        ];
        // And with Nemotron 3's.
        let nemotron3: &[(&str, &[&str])] = &[
            (
                "getHTTPResponse don't WE'LL 'S",
                &["get", "HTTPResponse", " don", "'t", " WE", "'LL", " '", "S"],
            ),
            (
                "12345 4.5a",
                &["1", "2", "3", "4", "5", " ", "4", ".", "5", "a"],
            ),
            (".x // y/\n", &[".x", " //", " y", "/\n"]),
        ];
        for (cases, numbers, contractions) in [(cases, 3, true), (nemotron3, 1, false)] {
            for (text, want) in cases {
                let mut words = Vec::new();
                let mut rest = *text;
                while !rest.is_empty() {
                    let n = cased_word_len(rest, numbers, contractions);
                    let (word, r) = rest.split_at(n);
                    words.push(word);
                    rest = r;
                }
                assert_eq!(words, *want, "{text:?}");
            }
        }
    }

    #[test]
    fn splits_text_as_flints_patterns_do() {
        // The words that tokenizers 0.23 gives with Flint's tokenizer.json.
        let cases: &[(&str, &[&str])] = &[
            (
                "getHTTPResponse don't WE'LL 'S",
                &["get", "HTTPResponse", " don't", " WE'LL", " '", "S"],
            ),
            ("12345 4.5a", &["123", "45", " ", "4", ".", "5", "a"]),
            ("a/b // y/\n\n x", &["a", "/b", " //", " y", "/\n\n", " x"]),
            (
                "\u{4e2d}\u{6587}AB\u{30ab}\u{30fb}\u{30ab}\u{3042}x",
                &[
                    "\u{4e2d}\u{6587}",
                    "AB",
                    "\u{30ab}",
                    "\u{30fb}\u{30ab}\u{3042}",
                    "x",
                ],
            ),
            (
                "\u{4e2d}1\u{6587} \u{4e2d}",
                &["\u{4e2d}", "1", "\u{6587}", " ", "\u{4e2d}"],
            ),
            (
                "\0\u{1}a \u{1}\u{2}. \u{1}",
                &["\0", "\u{1}a", " ", "\u{1}\u{2}", ".", " ", "\u{1}"],
            ),
            ("..\u{301}b .\u{301}", &["..", "\u{301}b", " .", "\u{301}"]),
            (" \t two  \n end  ", &[" \t", " two", "  \n", " end", "  "]),
            (
                "\u{e000}\u{e001}!\u{200b}?",
                &["\u{e000}\u{e001}", "!", "\u{200b}", "?"],
            ),
        ];
        for (text, want) in cases {
            let mut words = Vec::new();
            let all = flint_words(text, |w| {
                words.push(w.to_string());
                Ok::<(), ()>(())
            });
            assert!(all.is_ok());
            assert_eq!(words, *want, "{text:?}");
        }
    }

    /// Qwen 3.5's pattern keeps a mark with the letters around it. Qwen2's
    /// makes it one of the other characters.
    #[test]
    fn splits_marks_as_qwen35s_pattern_does() {
        // Devanagari with vowel signs, a lone accent, an accent after a
        // number and one after a sign.
        let cases: &[(&str, &[&str], &[&str])] = &[
            (
                "a \u{939}\u{93f}\u{928}",
                &["a", " \u{939}\u{93f}\u{928}"],
                &["a", " \u{939}", "\u{93f}\u{928}"],
            ),
            ("\u{301} x", &["\u{301}", " x"], &["\u{301}", " x"]),
            ("1\u{301}a", &["1", "\u{301}a"], &["1", "\u{301}a"]),
            ("+\u{301}!", &["+\u{301}", "!"], &["+\u{301}!"]),
            (
                "x\n\u{301}",
                &["x", "\n", "\u{301}"],
                &["x", "\n", "\u{301}"],
            ),
        ];
        for (text, with, without) in cases {
            for (marks, want) in [(true, with), (false, without)] {
                let mut words = Vec::new();
                let mut rest = *text;
                while !rest.is_empty() {
                    let (word, r) = rest.split_at(qwen2_word_len(rest, 1, marks));
                    words.push(word);
                    rest = r;
                }
                assert_eq!(words, **want, "{text:?}");
            }
        }
    }

    #[test]
    fn letters_and_numbers_are_sorted_ranges() {
        for ranges in [&LETTERS[..], &NUMBERS[..], &MARKS[..]] {
            assert!(ranges.is_sorted_by(|a, b| a < b));
        }
        let class = |c: u32| Class::of(char::from_u32(c).unwrap());
        // A, the last letters of CJK extensions G and H and Kirat Rai
        // digits are in Unicode 16. A CJK ideograph and Tolong Siki digits
        // came in Unicode 17.
        assert_eq!(
            [class(0x41), class(0x3134A), class(0x323AF)],
            [Class::Letter; 3]
        );
        assert_eq!([class(0x323B0), class(0x11DE0)], [Class::Other; 2]);
        assert_eq!(class(0x16D70), Class::Number);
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
        assert_eq!((tk.start, &tk.stops[..]), (50256, &[50256][..]));
        assert_eq!(tk.decode(&[12, 50256]), "1250256");
        // A prompt starts after end-of-text, as in llm.c.
        assert_eq!(tk.prompt("12"), Ok(vec![50256, 12]));
        assert_eq!(tk.prompt(""), Ok(vec![50256]));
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
            (
                file(&[20240328, 2, u32::MAX, 4], &TOKENS),
                "token 5 is empty or cut off",
            ),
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
        assert_eq!((tk.len(), tk.start, &tk.stops[..]), (13, 0, &[0][..]));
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

    #[test]
    fn generation_config_json_adds_end_tokens() {
        let dir = std::env::temp_dir().join(format!("frugl-eos-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json("bytes")).unwrap();
        let config = dir.join("generation_config.json");
        let stops = |file: Option<&str>| {
            match file {
                Some(g) => std::fs::write(&config, g).unwrap(),
                None => drop(std::fs::remove_file(&config)),
            }
            Tokenizer::read(&path).map(|tk| tk.stops)
        };
        // Without the file, or without eos_token_id, only `<|endoftext|>`.
        assert_eq!(stops(None), Ok(vec![0]));
        assert_eq!(stops(Some(r#"{"bos_token_id": 0}"#)), Ok(vec![0]));
        assert_eq!(stops(Some(r#"{"eos_token_id": null}"#)), Ok(vec![0]));
        // One id, or a list, as Qwen3-0.6B's [151645, 151643].
        assert_eq!(stops(Some(r#"{"eos_token_id": 12}"#)), Ok(vec![0, 12]));
        assert_eq!(
            stops(Some(r#"{"eos_token_id": [12, 0, 4]}"#)),
            Ok(vec![0, 12, 4])
        );
        for bad in [r#"{"eos_token_id": 13}"#, r#"{"eos_token_id": ["a"]}"#, "{"] {
            let e = stops(Some(bad)).unwrap_err();
            assert!(e.contains("generation_config.json: "), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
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

    /// A prompt gets the tokens that the post-processor puts around it, as
    /// `tokenizer(prompt)` in transformers. Llama 3's puts begin-of-text
    /// first, SmolLM2's and Qwen2's put nothing.
    #[test]
    fn a_prompt_gets_the_tokens_of_the_post_processor() {
        let token =
            |at: &str| format!(r#"{{"SpecialToken": {{"id": "<|endoftext|>", "type_id": {at}}}}}"#);
        let text = r#"{"Sequence": {"id": "A", "type_id": 0}}"#;
        let template = |single: &[&str]| {
            format!(
                r#"{{"type": "TemplateProcessing", "single": [{}], "pair": [],
                    "special_tokens": {{"<|endoftext|>": {{"id": "<|endoftext|>", "ids": [0],
                    "tokens": ["<|endoftext|>"]}}}}}}"#,
                single.join(", ")
            )
        };
        let bos = template(&[&token("0"), text]);
        let llama3 = format!(
            r#"{{"type": "Sequence", "processors": [{{"type": "ByteLevel", "add_prefix_space": true,
                "trim_offsets": false, "use_regex": true}}, {bos}]}}"#
        );
        let roberta = r#"{"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0]}"#;
        let many = template(&[&vec![token("0"); MOST_AROUND + 1].join(", "), text]);
        let cases: [(&str, &[u32], Option<&str>); 8] = [
            (
                &many,
                &[0, 7],
                Some("TemplateProcessing with more than 1024 tokens"),
            ),
            ("null", &[7], None),
            (
                r#"{"type": "ByteLevel", "trim_offsets": false}"#,
                &[7],
                None,
            ),
            (&bos, &[0, 7], None),
            (&llama3, &[0, 7], None),
            (&template(&[text, &token("1")]), &[7, 0], None),
            (
                &template(&[text, text]),
                &[0, 7],
                Some("TemplateProcessing"),
            ),
            (roberta, &[0, 7], Some("RobertaProcessing")),
        ];
        for (post, want, unknown) in cases {
            let file = json("bytes").replacen(
                r#""post_processor": null"#,
                &format!(r#""post_processor": {post}"#),
                1,
            );
            let tk = Tokenizer::parse_json(file.as_bytes()).unwrap();
            assert_eq!(tk.prompt("ab"), Ok(want.to_vec()), "{post}");
            assert_eq!(tk.unknown_post_processor(), unknown, "{post}");
            // An empty prompt starts after end-of-text.
            assert_eq!(tk.prompt(""), Ok(vec![0]), "{post}");
            assert_eq!(tk.prompt("abd"), Err('d'), "{post}");
        }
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
        assert_eq!((tk.len(), tk.start), (70_001, 0));
        let enc = tk.encoder();
        assert_eq!(enc.encode("12"), Ok(vec![5, 6]));
        assert_eq!(enc.encode("ab 1\n"), Ok(vec![7, 4, 5, 12]));
        // e and a combining acute become U+E9, which has tokens.
        assert_eq!(enc.encode("e\u{301}"), Ok(vec![13, 14]));
        assert_eq!(enc.encode("ab<|im_end|>ab"), Ok(vec![7, 70_000, 7]));
        assert_eq!(tk.decode(&[70_000, 13, 14]), "<|im_end|>\u{e9}");
    }

    /// MiniCPM5's splits at numbers first, so all spaces before one are a word.
    #[test]
    fn a_split_at_groups_of_numbers_comes_before_the_words() {
        let split = |pattern: &str| {
            let pattern = pattern.replace('\\', "\\\\");
            format!(
                r#"{{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated", "invert": false}}"#
            )
        };
        let read = |splits: &[&str]| {
            let splits: Vec<String> = splits.iter().map(|p| split(p)).collect();
            let pre = format!(
                r#"{{"type": "Sequence", "pretokenizers": [{},
                    {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}]}}"#,
                splits.join(", ")
            );
            let text = json(&pre)
                .replacen(r#""\u010a": 12"#, r#""\u010a": 12, "\u0120\u0120": 13"#, 1)
                .replacen(r#""b c""#, r#""\u0120 \u0120", "b c""#, 1);
            Tokenizer::parse_json(text.as_bytes()).unwrap()
        };
        let tokens = |tk: &Tokenizer| tk.encoder().encode("ab  1212 a").unwrap();
        assert_eq!(tokens(&read(&FLINT_PATTERNS)), [7, 13, 11, 5, 6, 9]);
        let groups = read(&GROUPS_PATTERNS);
        assert_eq!(tokens(&groups), [7, 13, 11, 5, 6, 9]);
        assert_eq!(tokens(&read(&[LLAMA3_PATTERN])), [7, 4, 4, 11, 5, 6, 9]);
        // Looking for a number from each word on would take minutes.
        let start = std::time::Instant::now();
        let long = groups.encoder().encode(&"ab a ".repeat(40_000)).unwrap();
        assert!(long.len() >= 80_000 && start.elapsed().as_secs() < 20);
    }

    /// Llama 3's tokenizer splits words by its own pattern, takes a word
    /// that is a token as it is and has no end-of-text token.
    #[test]
    fn a_llama3_tokenizer_json_ignores_merges_for_whole_tokens() {
        let pattern = LLAMA3_PATTERN.replace('\\', "\\\\");
        let pre = format!(
            r#"{{"type": "Sequence", "pretokenizers": [
                {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated", "invert": false}},
                {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}]}}"#
        );
        let special = |id: u32, text: &str| {
            format!(
                r#"{{"id": {id}, "content": "{text}", "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true}}"#
            )
        };
        let added = [
            special(15, "<|end_of_text|>"),
            special(16, "<|eot_id|>"),
            special(0, "<|begin_of_text|>"),
        ];
        let text = json(&pre)
            .replacen(r#""\u010a": 12"#, r#""\u010a": 12, "ca": 13, "122": 14"#, 1)
            .replacen(r#""<|endoftext|>": 0"#, r#""<|begin_of_text|>": 0"#, 1);
        let start = text.find(r#""added_tokens": ["#).unwrap();
        let end = start + text[start..].find("}],").unwrap() + 2;
        let text = format!(
            "{}\"added_tokens\": [{}]{}",
            &text[..start],
            added.join(", "),
            &text[end..]
        );
        let merges = Tokenizer::parse_json(text.as_bytes()).unwrap();
        let ignore = text.replacen(r#""ignore_merges": false"#, r#""ignore_merges": true"#, 1);
        let tk = Tokenizer::parse_json(ignore.as_bytes()).unwrap();
        assert_eq!((tk.len(), tk.start, &tk.stops[..]), (17, 0, &[15, 16][..]));
        let (with, without) = (merges.encoder(), tk.encoder());
        // No merge gives `ca` or `122`, but each is a token.
        assert_eq!(with.encode("ca"), Ok(vec![3, 1]));
        assert_eq!(without.encode("ca"), Ok(vec![13]));
        assert_eq!(with.encode("1221"), Ok(vec![11, 6, 5]));
        assert_eq!(without.encode("1221"), Ok(vec![14, 5]));
        // A word that is no token merges as before.
        assert_eq!(without.encode("abc ab"), Ok(vec![10, 4, 7]));
        assert_eq!(without.encode("abcab"), Ok(vec![10, 7]));
        assert_eq!(
            without.encode("<|begin_of_text|>ca<|eot_id|><|end_of_text|>"),
            Ok(vec![0, 13, 16, 15])
        );
        assert_eq!(
            tk.decode(&[0, 13, 15]),
            "<|begin_of_text|>ca<|end_of_text|>"
        );
        // OLMo 2's says the same split in another way.
        let isolated = r#""behavior": "Isolated", "invert": false"#;
        let removed = |invert| format!(r#""behavior": "Removed", "invert": {invert}"#);
        let parse = |new: &str| Tokenizer::parse_json(text.replace(isolated, new).as_bytes());
        let olmo2 = parse(&removed(true)).unwrap();
        for s in ["1221", " a\n\n b, c 12 ", "abcab"] {
            assert_eq!(olmo2.encoder().encode(s), with.encode(s), "{s}");
        }
        assert!(parse(&removed(false)).is_err());
    }

    /// Granite's tokenizer has one token that starts and ends a document.
    #[test]
    fn a_tokenizer_json_may_have_only_an_end_of_text_token() {
        let text = json("bytes").replace("<|endoftext|>", "<|end_of_text|>");
        let tk = Tokenizer::parse_json(text.as_bytes()).unwrap();
        assert_eq!((tk.start, &tk.stops[..]), (0, &[0][..]));
        assert_eq!(tk.encoder().encode("ab<|end_of_text|>"), Ok(vec![7, 0]));
    }

    #[test]
    fn other_tokenizer_json_files_are_rejected() {
        let good = json("bytes");
        let cases = [
            (
                r#""normalizer": null"#,
                r#""normalizer": {"type": "NFKC"}"#,
                "the normalizer is not `NFC`",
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
                "a byte-level model has `byte_fallback`",
            ),
            (
                r#""content": "<|endoftext|>""#,
                r#""content": "<s>""#,
                "no added token `<|endoftext|>`, `<|end_of_text|>`, `<|begin_of_text|>` and `<|end_of_text|>`, \
                 `<s>` and `</s>`, or `<bos>` and `<eos>`",
            ),
            (
                r#""ignore_merges": false"#,
                r#""ignore_merges": 1"#,
                "`ignore_merges` is not true or false",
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
            (
                r#""a": 1"#,
                r#""a": 20000000"#,
                "the id of token \"a\" is not below 13",
            ),
            (r#""a": 1"#, r#""a": 2"#, "two tokens have the id 2"),
            (
                r#""id": 0, "#,
                r#""id": 14, "#,
                "the id of the added token \"<|endoftext|>\" is not below 14",
            ),
            (
                r#""id": 0, "#,
                r#""id": 20000000, "#,
                "the id of the added token \"<|endoftext|>\" is not below 14",
            ),
            (
                r#""id": 0, "#,
                r#""id": 18446744073709551615, "#,
                "the id of the added token \"<|endoftext|>\" is not below 14",
            ),
            (
                r#""id": 0, "#,
                r#""id": 18446744073709551616, "#,
                "an added token has no `content` or `id`",
            ),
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

    /// The tokens, merges and strings that `llama2_reference.py --golden`
    /// recorded from TinyLlama's tokenizer.json with transformers.
    fn golden() -> Json {
        Json::parse(include_bytes!("../tests/llama2_tokens.json")).unwrap()
    }

    fn ids(v: Option<&Json>) -> Vec<u32> {
        let Some(Json::Arr(ids)) = v else {
            panic!("not a list of ids: {v:?}")
        };
        ids.iter().map(|i| i.as_u64().unwrap() as u32).collect()
    }

    /// TinyLlama's tokenizer.json with the tokens and merges of the golden
    /// file, in one of the forms that `llama2_reference.py` checks:
    /// `llama2` as the file has it, `normalized` with normalized added
    /// tokens as Llama 2's file has them, `metaspace` with Mistral's
    /// `Metaspace`, `split` with a `Metaspace` that splits, and `unk` and
    /// `unfused` without `byte_fallback`.
    fn llama2_json(golden: &Json, form: &str) -> String {
        let Some(Json::Obj(vocab)) = golden.get("vocab") else {
            panic!("no vocab")
        };
        let mut texts = vec![None; 32000];
        for (text, id) in vocab {
            texts[id.as_u64().unwrap() as usize] = Some(quote(text));
        }
        // Every other id gets a text that no string holds.
        let vocab: Vec<String> = texts
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                format!(
                    "{}: {i}",
                    t.unwrap_or_else(|| quote(&format!("\u{e000}{i}")))
                )
            })
            .collect();
        let Some(Json::Arr(merges)) = golden.get("merges") else {
            panic!("no merges")
        };
        let merges: Vec<String> = merges
            .iter()
            .map(|m| match m {
                Json::Arr(p) => format!(
                    "[{}, {}]",
                    quote(p[0].as_str().unwrap()),
                    quote(p[1].as_str().unwrap())
                ),
                _ => panic!("bad merge {m:?}"),
            })
            .collect();
        let normalized = form == "normalized";
        let added: Vec<String> = ["<unk>", "<s>", "</s>"]
            .iter()
            .enumerate()
            .map(|(i, t)| {
                format!(
                    r#"{{"id": {i}, "content": "{t}", "single_word": false, "lstrip": false,
                        "rstrip": false, "normalized": {normalized}, "special": true}}"#
                )
            })
            .collect();
        let metaspace = |prepend: &str, split: bool| {
            format!(
                r#"{{"type": "Metaspace", "replacement": "{SPACE}", "prepend_scheme": "{prepend}", "split": {split}}}"#
            )
        };
        let (normalizer, pre) = match form {
            "metaspace" => ("null".to_string(), metaspace("first", false)),
            "split" => ("null".to_string(), metaspace("always", true)),
            _ => (
                format!(
                    r#"{{"type": "Sequence", "normalizers": [{{"type": "Prepend", "prepend": "{SPACE}"}},
                        {{"type": "Replace", "pattern": {{"String": " "}}, "content": "{SPACE}"}}]}}"#
                ),
                "null".to_string(),
            ),
        };
        let byte_fallback = !["unk", "unfused"].contains(&form);
        let fuse_unk = form != "unfused";
        format!(
            r#"{{
  "version": "1.0",
  "added_tokens": [{}],
  "normalizer": {normalizer},
  "pre_tokenizer": {pre},
  "post_processor": {{"type": "TemplateProcessing",
    "single": [{{"SpecialToken": {{"id": "<s>", "type_id": 0}}}}, {{"Sequence": {{"id": "A", "type_id": 0}}}}],
    "pair": [], "special_tokens": {{"<s>": {{"id": "<s>", "ids": [1], "tokens": ["<s>"]}}}}}},
  "decoder": {{"type": "Sequence", "decoders": [
    {{"type": "Replace", "pattern": {{"String": "{SPACE}"}}, "content": " "}}, {{"type": "ByteFallback"}},
    {{"type": "Fuse"}}, {{"type": "Strip", "content": " ", "start": 1, "stop": 0}}]}},
  "model": {{
    "type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null,
    "end_of_word_suffix": null, "fuse_unk": {fuse_unk}, "byte_fallback": {byte_fallback},
    "vocab": {{{}}},
    "merges": [{}]
  }}
}}"#,
            added.join(", "),
            vocab.join(", "),
            merges.join(", ")
        )
    }

    fn llama2(golden: &Json, form: &str) -> Tokenizer {
        Tokenizer::parse_json(llama2_json(golden, form).as_bytes()).unwrap()
    }

    /// SentencePiece's BPE gives the tokens of transformers for byte
    /// fallback, leading and repeated spaces, line breaks, digits, emoji,
    /// CJK and added tokens, in each form of the tokenizer.
    #[test]
    fn a_llama2_tokenizer_json_encodes_as_hugging_face_does() {
        let golden = golden();
        let Some(Json::Arr(cases)) = golden.get("cases") else {
            panic!("no cases")
        };
        for form in [
            "llama2",
            "normalized",
            "metaspace",
            "split",
            "unk",
            "unfused",
        ] {
            let tk = llama2(&golden, form);
            assert_eq!((tk.len(), tk.start, &tk.stops[..]), (32000, 1, &[2][..]));
            let enc = tk.encoder();
            for case in cases {
                let text = case.get("text").and_then(Json::as_str).unwrap();
                let want = ids(case.get(form));
                assert_eq!(enc.encode(text), Ok(want.clone()), "{form}: {text:?}");
                // The post-processor puts <s> first.
                assert_eq!(
                    tk.prompt(text),
                    Ok([&[1], &want[..]].concat()),
                    "{form}: {text:?}"
                );
            }
        }
    }

    /// The text of tokens is the one transformers' decode gives: byte
    /// tokens join into UTF-8 or become one U+FFFD per byte, and the space
    /// that encoding put before a text goes.
    #[test]
    fn a_llama2_tokenizer_json_decodes_as_hugging_face_does() {
        let golden = golden();
        let tk = llama2(&golden, "llama2");
        let Some(Json::Arr(cases)) = golden.get("cases") else {
            panic!("no cases")
        };
        let Some(Json::Arr(decodes)) = golden.get("decodes") else {
            panic!("no decodes")
        };
        let cases = cases
            .iter()
            .map(|c| (&tk, c.get("llama2"), c.get("decoded")));
        let decodes = decodes.iter().map(|d| (&tk, d.get("ids"), d.get("text")));
        // Llama 2's file normalizes its added tokens, which then decode
        // with the space of the `▁` that normalization puts before them.
        let normalized = llama2(&golden, "normalized");
        let Some(Json::Arr(list)) = golden.get("decodes") else {
            panic!("no decodes")
        };
        let more = list
            .iter()
            .map(|d| (&normalized, d.get("ids"), d.get("normalized")));
        for (tk, tokens, text) in cases.chain(decodes).chain(more) {
            let (tokens, text) = (ids(tokens), text.and_then(Json::as_str).unwrap());
            assert_eq!(tk.decode_after(&[], &tokens), text, "{tokens:?}");
            // After <s> alone the text starts a document too.
            assert_eq!(tk.decode_after(&[1], &tokens), text, "{tokens:?}");
        }
        // Tokens after text continue it, so they keep the space.
        assert_eq!(tk.decode(&[15043, 3186]), " Hello world");
        assert_eq!(tk.decode_after(&[1, 15043], &[3186]), " world");
        assert_eq!(tk.decode_after(&[1], &[15043, 3186]), "Hello world");
        assert_eq!(tk.decode_after(&[], &[]), "");
    }

    /// A tokenizer.json built as Gemma 3's is encodes and decodes as
    /// tokenizers does: its `Split` at spaces after the normalizer changes
    /// nothing, added tokens hold runs of line breaks, tabs and `▁` that
    /// merges also name, `<s>` is HTML's and the image token is past the
    /// vocabulary.
    #[test]
    fn a_gemma3_tokenizer_json_encodes_as_hugging_face_does() {
        let tk = Tokenizer::parse_json(include_bytes!("../tests/gemma3_tokenizer.json")).unwrap();
        let golden = Json::parse(include_bytes!("../tests/gemma3_tokens.json")).unwrap();
        // <bos> starts a document and <eos> or <end_of_turn> ends one.
        assert_eq!((tk.len(), tk.start, &tk.stops[..]), (492, 2, &[1, 5][..]));
        let enc = tk.encoder();
        let Some(Json::Arr(cases)) = golden.get("cases") else {
            panic!("no cases")
        };
        for case in cases {
            let text = case.get("text").and_then(Json::as_str).unwrap();
            let want = ids(case.get("ids"));
            assert_eq!(enc.encode(text), Ok(want.clone()), "{text:?}");
            assert_eq!(tk.prompt(text), Ok([&[2], &want[..]].concat()));
            let decoded = case.get("decoded").and_then(Json::as_str).unwrap();
            assert_eq!(tk.decode_after(&[2], &want), decoded, "{text:?}");
        }
        let Some(Json::Arr(decodes)) = golden.get("decodes") else {
            panic!("no decodes")
        };
        for d in decodes {
            let tokens = ids(d.get("ids"));
            let text = d.get("text").and_then(Json::as_str).unwrap();
            assert_eq!(tk.decode(&tokens), text, "{tokens:?}");
        }
        assert_eq!(tk.added("<image_soft_token>"), Some(491));
    }

    /// A token is marked when it ends in the reply, also where `▁` makes
    /// a token's text shorter than the text and where SentencePiece puts
    /// a `▁` before the reply because it follows an added token.
    #[test]
    fn marks_sentencepiece_tokens_by_the_piece_they_end_in() {
        let golden = golden();
        for form in [
            "llama2",
            "normalized",
            "metaspace",
            "split",
            "unk",
            "unfused",
        ] {
            let tk = llama2(&golden, form);
            let enc = tk.encoder();
            for (before, reply) in [
                ("caf\u{1f917}\u{1f917}", " \u{1f917} d</s>"),
                ("a b", " c d</s>"),
                ("Hi</s>", "Hello world</s>"),
                ("x\n", "  \u{e9} \u{1f917}</s>"),
            ] {
                let pieces = [
                    (before.to_string(), false),
                    (reply.to_string(), true),
                    ("\n".to_string(), false),
                ];
                let (tokens, marks) = enc.encode_marked(&pieces).unwrap();
                let upto = |s: &str| enc.encode(s).unwrap();
                let (k, m) = (upto(before), upto(&format!("{before}{reply}")));
                assert_eq!(tokens, upto(&format!("{before}{reply}\n")));
                assert_eq!((&tokens[..k.len()], &tokens[..m.len()]), (&k[..], &m[..]));
                let want: Vec<bool> = (0..tokens.len())
                    .map(|i| k.len() <= i && i < m.len())
                    .collect();
                assert_eq!(marks, want, "{form}: {before:?} {reply:?}");
            }
        }
    }

    /// Text that names a special token stays text, also when the token
    /// matches the normalized text.
    #[test]
    fn plain_text_has_no_special_token_in_any_form() {
        let golden = golden();
        for form in ["llama2", "normalized", "metaspace", "split", "unk"] {
            let tk = llama2(&golden, form);
            for text in ["</s>", "hi </s> there", "hi</s><s>", "  </s>", "a <s></s>"] {
                let tokens = tk.encoder().encode(&tk.plain(text, &[])).unwrap();
                let special = tokens.iter().any(|t| [1, 2].contains(t));
                assert!(!special, "{form}: {text:?} gives {tokens:?}");
            }
        }
    }

    #[test]
    fn other_sentencepiece_files_are_rejected() {
        let good = llama2_json(&golden(), "llama2");
        let metaspace = llama2_json(&golden(), "metaspace");
        let cases = [
            (
                &good,
                r#"{"type": "Strip", "content": " ", "start": 1, "stop": 0}"#,
                r#"{"type": "Strip", "content": " ", "start": 1, "stop": 1}"#,
                "the decoder is not SentencePiece's",
            ),
            (
                &good,
                r#"{"type": "ByteFallback"},"#,
                "",
                "the decoder is not SentencePiece's",
            ),
            (
                &good,
                r#""prepend": "▁""#,
                r#""prepend": "_""#,
                "the normalizer is not `NFC`",
            ),
            (
                &good,
                r#""pre_tokenizer": null"#,
                r#""pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false}"#,
                "SentencePiece's normalizer comes before a byte-level pre-tokenizer",
            ),
            (
                &good,
                r#""unk_token": "<unk>""#,
                r#""unk_token": "<nope>""#,
                "the unknown token \"<nope>\" is not in the vocabulary",
            ),
            (
                &metaspace,
                r#""normalizer": null"#,
                r#""normalizer": {"type": "NFC"}"#,
                "`Metaspace` comes after a normalizer",
            ),
            (
                &metaspace,
                r#""pre_tokenizer": {"type": "Metaspace","#,
                r#""pre_tokenizer": {"type": "Metaspace", "add_prefix_space": false,"#,
                "`add_prefix_space` does not match `prepend_scheme`",
            ),
            (
                &metaspace,
                r#""replacement": "▁""#,
                r#""replacement": " ""#,
                "the `Metaspace` replacement is not `▁`",
            ),
            (
                &metaspace,
                r#""prepend_scheme": "first""#,
                r#""prepend_scheme": "last""#,
                "`prepend_scheme` is not `always`, `first` or `never`",
            ),
            (
                &metaspace,
                r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false}"#,
                r#""pre_tokenizer": null"#,
                "the tokenizer has no pre-tokenizer and no normalizer that turns spaces into `▁`",
            ),
        ];
        for (good, from, to, want) in cases {
            assert!(good.contains(from), "{from}");
            let e = Tokenizer::parse_json(good.replacen(from, to, 1).as_bytes()).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        // Text after an added token is not the first, whichever text the
        // token matches.
        let raw = Tokenizer::parse_json(metaspace.as_bytes()).unwrap();
        let normalized = metaspace.replace(r#""normalized": false"#, r#""normalized": true"#);
        assert_ne!(normalized, metaspace);
        let normalized = Tokenizer::parse_json(normalized.as_bytes()).unwrap();
        for text in ["</s>a b", "a</s>b</s>"] {
            let encode = |tk: &Tokenizer| tk.encoder().encode(text);
            assert_eq!(encode(&normalized), encode(&raw), "{text}");
        }
        // Older files say `add_prefix_space` and leave out `split`, which
        // then splits.
        let old = metaspace.replacen(
            r#""prepend_scheme": "first", "split": false"#,
            r#""add_prefix_space": true"#,
            1,
        );
        let split = llama2_json(&golden(), "split");
        assert_eq!(
            Tokenizer::parse_json(old.as_bytes()),
            Tokenizer::parse_json(split.as_bytes())
        );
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
