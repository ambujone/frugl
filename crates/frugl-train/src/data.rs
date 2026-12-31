//! Training data, read as characters or as llm.c token files, and batches.

use crate::chat::{Chats, Conversation, Prompt, Template, read_conversations, read_prompts};
use crate::columns::Columns;
use crate::pictures::Placed;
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
        // Whether each character up to the last one is in a text, in place of
        // a list of all of them to sort: a text can have millions.
        let mut seen: Vec<bool> = Vec::new();
        for c in texts.into_iter().flat_map(str::chars) {
            if seen.len() <= c as usize {
                seen.resize(c as usize + 1, false);
            }
            seen[c as usize] = true;
        }
        let places = (0..seen.len()).filter(|&i| seen[i]);
        Vocab {
            chars: places.filter_map(|i| char::from_u32(i as u32)).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// The token of `c`, if it is in the vocabulary.
    pub fn id(&self, c: char) -> Option<u32> {
        self.chars.binary_search(&c).ok().map(|i| i as u32)
    }

    /// The tokens of `text`, or the first character not in the vocabulary.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, char> {
        // The tokens of ASCII characters come from a table. Most texts have
        // few others and a data file can have millions of characters.
        let mut ascii = [None; 128];
        for (i, &c) in self.chars.iter().enumerate() {
            match ascii.get_mut(c as usize) {
                Some(id) => *id = Some(i as u32),
                None => break,
            }
        }
        let mut tokens = Vec::with_capacity(text.chars().count());
        for c in text.chars() {
            let id = match ascii.get(c as usize) {
                Some(&id) => id,
                None => self.id(c),
            };
            tokens.push(id.ok_or(c)?);
        }
        Ok(tokens)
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
    /// Text whose every line is a question and its answer, for a program
    /// that reads its data with `lines`.
    Lines(Lines),
    /// Token ids, used as they are.
    Tokens(Tokens),
    /// Conversations, which a tokenizer and its chat template turn into
    /// tokens.
    Chats(Vec<Conversation>),
    /// Preference pairs, as conversations: each one that ends with the
    /// chosen reply followed by the one that ends with the rejected reply.
    Pairs(Vec<Conversation>),
    /// Prompts that GRPO draws replies to, from a `.jsonl` file of a
    /// program with a `reward` clause.
    Prompts(Vec<Prompt>),
    /// The columns that a program with a `batch` clause names.
    Columns(Columns),
}

/// The data of a source that a trainer draws batches from.
#[derive(Clone, PartialEq, Debug)]
pub enum Source {
    /// The tokens of text or of a token file. A batch row is a window of
    /// them at a random position.
    Tokens(Tokens),
    /// The lines of text, each a question and its answer. A batch row is
    /// one line.
    Lines(Rows),
    /// Conversations. A batch row is one conversation.
    Chats(Chats),
    /// Prompts that GRPO draws replies to.
    Prompts(Prompts),
    /// Named columns. A batch row is one row of each.
    Columns(Columns),
}

impl Source {
    /// The tokens of a source of text or token files.
    pub fn tokens(&self) -> Option<&Tokens> {
        match self {
            Source::Tokens(t) => Some(t),
            Source::Lines(_) | Source::Chats(_) | Source::Prompts(_) | Source::Columns(_) => None,
        }
    }
}

/// The question and the answer of `line`, which `separator` parts where it
/// is in it for the first time, without the spaces around them.
pub fn question_and_answer<'l>(
    line: &'l str,
    separator: &str,
) -> Result<(&'l str, &'l str), String> {
    let (question, answer) = (line.split_once(separator))
        .ok_or_else(|| format!("no {separator:?} between a question and its answer"))?;
    let (question, answer) = (question.trim(), answer.trim());
    for (part, what) in [(question, "question before"), (answer, "answer after")] {
        if part.is_empty() {
            return Err(format!("no {what} {separator:?}"));
        }
    }
    Ok((question, answer))
}

/// Text whose every line is a question and its answer.
#[derive(Clone, PartialEq, Debug)]
pub struct Lines {
    /// The lines that are not blank, each ended by a line break and without
    /// the spaces around its question and its answer.
    pub(crate) text: String,
    /// The number of characters before the answer of each line.
    answers: Vec<usize>,
}

impl Lines {
    /// Cuts each line of `text` where `separator` is in it for the first
    /// time. Fails if a line has no question or no answer, or if one has
    /// more than the `t` characters that the model sees.
    pub(crate) fn cut(text: &str, separator: &str, t: usize) -> Result<Lines, String> {
        let mut lines = Lines {
            text: String::new(),
            answers: Vec::new(),
        };
        // The longest line and its number.
        let mut longest = (0, 0);
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let (question, answer) =
                question_and_answer(line, separator).map_err(|e| format!("{}: {e}", i + 1))?;
            let start = question.chars().count() + separator.chars().count();
            longest = longest.max((start + answer.chars().count(), i + 1));
            lines.text.extend([question, separator, answer, "\n"]);
            lines.answers.push(start);
        }
        let (most, line) = longest;
        if most == 0 {
            return Err(" no lines with a question and its answer".into());
        }
        if most > t {
            return Err(format!(
                "{line}: the longest line has {most} characters, but the third value of `lines` \
                 is {t}, set it to at least {most}"
            ));
        }
        Ok(lines)
    }

    /// The rows that batches take. Only the answer of a line and the line
    /// break that ends it count.
    pub(crate) fn rows(&self, vocab: &Vocab) -> Rows {
        let row = |(line, &start): (&str, &usize)| {
            let tokens = vocab.encode(line).expect("the vocabulary has every line");
            let marks = (0..tokens.len()).map(|i| i >= start).collect();
            (tokens, marks)
        };
        let lines = self.text.split_inclusive('\n');
        Rows {
            rows: lines.zip(&self.answers).map(row).collect(),
            pictures: Vec::new(),
            pad: vocab.id('\n').expect("every line ends with a line break"),
            paired: false,
        }
    }
}

/// Examples of which only some tokens count in the loss: the lines of
/// `lines` data or conversations.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Rows {
    /// The tokens of each example, at most `T + 1`, and whether each is a
    /// target the loss counts.
    pub(crate) rows: Vec<(Vec<u32>, Vec<bool>)>,
    /// The pictures of each conversation, or nothing for lines.
    pub(crate) pictures: Vec<Vec<Placed>>,
    /// The token after the end of a shorter example.
    pub(crate) pad: u32,
    /// Whether rows 2i and 2i + 1 are a preference pair, which batches
    /// keep together in that order.
    pub paired: bool,
}

impl Rows {
    /// The number of rows that batches draw from.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The tokens of the rows and how many of them the loss counts.
    pub fn counts(&self) -> (usize, usize) {
        (self.rows.iter()).fold((0, 0), |(n, k), r| {
            (n + r.0.len(), k + r.1.iter().filter(|&&m| m).count())
        })
    }

    /// The tokens of row `r` that a model has to read: those up to the last
    /// target that counts.
    pub(crate) fn end(&self, r: usize) -> usize {
        self.rows[r].1.iter().rposition(|&m| m).unwrap_or(0)
    }

    /// The batch whose row `r` is row `rows[r]`, as `t` tokens and the
    /// tokens after them. A shorter example is padded and its mask is 0
    /// there, so the padding never counts. Causal attention keeps it from
    /// changing the tokens before it.
    pub fn batch(&self, rows: &[usize], t: usize) -> Batch {
        let n = rows.len() * t;
        let [mut idx, mut tgt, mut mask] = [(); 3].map(|_| Vec::with_capacity(n));
        for &r in rows {
            let (tokens, marks) = &self.rows[r];
            for i in 0..t {
                let at = |i: usize| tokens.get(i).copied().unwrap_or(self.pad) as f64;
                idx.push(at(i));
                tgt.push(at(i + 1));
                mask.push(f64::from(marks.get(i + 1) == Some(&true)));
            }
        }
        Batch {
            idx,
            tgt,
            mask: Some(mask),
            adv: None,
        }
    }

    /// The pictures of each row of [`Rows::batch`].
    pub(crate) fn placed(&self, rows: &[usize]) -> Vec<Vec<Placed>> {
        let of = |&r: &usize| self.pictures.get(r).cloned().unwrap_or_default();
        rows.iter().map(of).collect()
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
                    "{}:{}: the prompt has {} tokens, which leave no room for a reply in T = {t}. \
                     Make it shorter or set a larger T in the program",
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
    #[cfg(all(
        any(unix, windows),
        target_endian = "little",
        target_pointer_width = "64"
    ))]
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
            #[cfg(all(
                any(unix, windows),
                target_endian = "little",
                target_pointer_width = "64"
            ))]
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

    /// Whether these are the tokens of `file`, the bytes of a token file.
    pub(crate) fn are_of(&self, file: &[u8]) -> bool {
        let Some((head, body)) = file.split_at_checked(HEADER) else {
            return false;
        };
        // The same bytes are other tokens with another width.
        let of = |kind: [u32; 2]| head[..8] == *kind.map(u32::to_le_bytes).as_flattened();
        match self.ids() {
            Ids::Short(s) => of(SHORT) && (body.chunks(2)).eq(s.iter().map(|k| k.to_le_bytes())),
            Ids::Long(s) => of(LONG) && (body.chunks(4)).eq(s.iter().map(|k| k.to_le_bytes())),
        }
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
            #[cfg(all(
                any(unix, windows),
                target_endian = "little",
                target_pointer_width = "64"
            ))]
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
        Some("txt") => crate::read_text(path)
            .map(Data::Text)
            .map_err(|e| err(crate::io_message(&e))),
        Some("jsonl") if prompts => read_prompts(path).map(Data::Prompts),
        Some("jsonl") => read_conversations(path).map(|(c, pairs)| match pairs {
            true => Data::Pairs(c),
            false => Data::Chats(c),
        }),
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
        // nanoGPT writes its tokens without a header.
        [m, _] => {
            if len / 2 > u32::MAX.into() {
                return Err(format!(
                    "not an llm.c token file (magic {m}). If it holds uint16 tokens and no header, \
                     as nanoGPT writes them, split it: a file with a header has at most {} tokens",
                    u32::MAX
                ));
            }
            let quoted = |p: &Path| match cfg!(windows) {
                true => format!("\"{}\"", p.display()),
                false => format!("'{}'", p.display().to_string().replace('\'', "'\\''")),
            };
            // A name of its own, since train.bin comes with a val.bin.
            let new = path.with_extension("tokens.bin");
            return Err(format!(
                "not an llm.c token file (magic {m}). If it holds uint16 tokens and no header, as \
                 nanoGPT writes them, this writes {} with the header, for your program to read:\n  \
                 python3 -c \"import os, shutil, struct, sys; a, b = sys.argv[1:]; o = open(b, \
                 'wb'); o.write(struct.pack('<256I', {}, {}, os.path.getsize(a) // 2, *[0] * \
                 253)); shutil.copyfileobj(open(a, 'rb'), o)\" {} {}",
                new.file_name().unwrap_or_default().display(),
                SHORT[0],
                SHORT[1],
                quoted(path),
                quoted(&new)
            ));
        }
    };
    let n = word(2) as usize;
    let body = len - HEADER as u64;
    if body != (width * n) as u64 {
        return Err(format!(
            "the header gives {n} tokens ({} bytes), but {body} bytes follow it",
            width * n
        ));
    }
    #[cfg(all(
        any(unix, windows),
        target_endian = "little",
        target_pointer_width = "64"
    ))]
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

/// A read-only mapping of a token file. The file's little-endian tokens are
/// used in place, so this needs a little-endian machine.
#[cfg(all(
    any(unix, windows),
    target_endian = "little",
    target_pointer_width = "64"
))]
mod map {
    use crate::sys;

    /// Bytes read at a time when a scan reads the file.
    const CHUNK: usize = 4 << 20;

    pub struct Map {
        ptr: *const u8,
        bytes: usize,
        tokens: usize,
        /// The bytes of a token: 2 or 4.
        width: usize,
        file: std::fs::File,
    }

    // SAFETY: a mapping belongs to the process and not to a thread, so any
    // thread may read and free it.
    unsafe impl Send for Map {}
    // SAFETY: a `Map` only ever reads its mapping.
    unsafe impl Sync for Map {}

    impl Map {
        /// Maps the header and `tokens` tokens of `width` bytes of `file`,
        /// or gives the file back if the system cannot map it.
        pub fn new(file: std::fs::File, tokens: usize, width: usize) -> Result<Map, std::fs::File> {
            assert!(width == 2 || width == 4, "a token has 2 or 4 bytes");
            let bytes = super::HEADER + width * tokens;
            let Some(ptr) = sys::map_file(&file, bytes) else {
                return Err(file);
            };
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
                sys::read_exact_at(&self.file, chunk, (super::HEADER + w * done) as u64)?;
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
            // SAFETY: `new` mapped the header and `tokens` tokens of `width`
            // bytes, which stay mapped as long as `self`. The header is 1024
            // bytes and mappings start on a page, so the tokens are aligned.
            // frugl never writes to a file that it has mapped. It cannot check
            // that no other program does during a run.
            unsafe {
                let start = self.ptr.add(super::HEADER);
                match self.width {
                    2 => super::Ids::Short(std::slice::from_raw_parts(start.cast(), self.tokens)),
                    _ => super::Ids::Long(std::slice::from_raw_parts(start.cast(), self.tokens)),
                }
            }
        }
    }

    impl Drop for Map {
        fn drop(&mut self) {
            // SAFETY: `new` mapped these bytes. Slices of them borrow `self`.
            unsafe { sys::unmap_file(self.ptr, self.bytes) };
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
    /// What the rewards of the replies give each target. `None` gives every
    /// target 1.
    pub adv: Option<Scored>,
}

/// What each target of a batch gets from the reward of the reply it is in, 0
/// for a target that no reply holds.
#[derive(Clone, PartialEq, Debug)]
pub struct Scored {
    /// What `batch.adv` reads: the weight of the target, such as the
    /// advantage of its reply.
    pub adv: Vec<f64>,
    /// What `batch.reward` reads: the reward of its reply as the command
    /// gave it.
    pub reward: Vec<f64>,
}

impl Batch {
    /// The mask of the batch, with every target counted if it has none.
    pub fn mask(&self) -> std::borrow::Cow<'_, [f64]> {
        match &self.mask {
            Some(m) => m.into(),
            None => vec![1.0; self.tgt.len()].into(),
        }
    }

    /// Whether every weight of the batch is 0, as in a group of replies that
    /// all score the same.
    pub(crate) fn teaches_nothing(&self) -> bool {
        (self.adv.as_ref()).is_some_and(|w| w.adv.iter().all(|x| *x == 0.0))
    }

    /// The weights of the batch, 1 for every target if it has none.
    pub fn adv(&self) -> std::borrow::Cow<'_, [f64]> {
        match &self.adv {
            Some(w) => (&w.adv).into(),
            None => vec![1.0; self.tgt.len()].into(),
        }
    }

    /// The rewards of the batch, 1 for every target if it has none.
    pub fn reward(&self) -> std::borrow::Cow<'_, [f64]> {
        match &self.adv {
            Some(w) => (&w.reward).into(),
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
#[derive(Clone)]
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

    /// Puts `v` in a random order.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_know_the_file_that_they_come_from() {
        let path = std::env::temp_dir().join(format!("frugl-are-of-{}.bin", std::process::id()));
        for vocab in [1 << 16, 1 << 17] {
            write_tokens(&path, &[1, 2, 300], vocab).unwrap();
            let tokens = read_tokens(&path).unwrap();
            let mut file = std::fs::read(&path).unwrap();
            assert!(tokens.are_of(&file));
            assert!(!tokens.are_of(&file[..HEADER + 2]));
            assert!(!tokens.are_of(&[]));
            file[HEADER] = 9;
            assert!(!tokens.are_of(&file));
        }
        // The same bytes as 32-bit tokens and as 16-bit ones.
        write_tokens(&path, &[1, 0, 2, 0], 1 << 16).unwrap();
        let short = read_tokens(&path).unwrap();
        write_tokens(&path, &[1, 2], 1 << 17).unwrap();
        assert!(!short.are_of(&std::fs::read(&path).unwrap()));
        std::fs::remove_file(&path).unwrap();
    }

    /// The characters of a vocabulary are in the order of their numbers, on
    /// both sides of the gap that Unicode leaves for UTF-16.
    #[test]
    fn a_vocabulary_holds_every_character() {
        let text = "b\u{10ffff}a\n\u{e000}é😀\u{d7ff}\0b";
        let vocab = Vocab::new([text, "漢a"]);
        let all = "\0\nabé漢\u{d7ff}\u{e000}😀\u{10ffff}";
        assert_eq!(vocab.chars, all.chars().collect::<Vec<_>>());
        let tokens = vocab.encode(text).unwrap();
        assert_eq!(tokens, [3, 9, 2, 1, 7, 4, 8, 6, 0, 3]);
        assert_eq!(vocab.decode(&tokens), text);
        assert_eq!(vocab.encode("abc"), Err('c'));
        assert_eq!(vocab.encode("aö"), Err('ö'));
        assert!(Vocab::new([""]).is_empty());
    }

    /// The mark that Windows programs write at the start of a UTF-8 file is
    /// no part of the data.
    #[test]
    fn a_mark_at_the_start_is_left_out() {
        let dir = std::env::temp_dir().join(format!("frugl-mark-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let read = |name: &str, text: &str, prompts| {
            let path = dir.join(name);
            std::fs::write(&path, format!("\u{feff}{text}")).unwrap();
            read_data(&path, prompts).unwrap()
        };
        let Data::Text(text) = read("a.txt", "a > b\n", false) else {
            panic!("no text")
        };
        assert_eq!(text, "a > b\n");
        let user = r#"{"role": "user", "content": "a"}"#;
        let reply = r#"{"role": "assistant", "content": "b"}"#;
        let chat = format!(r#"{{"messages": [{user}, {reply}]}}"#);
        assert!(matches!(read("a.jsonl", &chat, false), Data::Chats(c) if c.len() == 1));
        let pair = format!(r#"{{"prompt": "a", "chosen": [{reply}], "rejected": [{reply}]}}"#);
        assert!(matches!(read("a.jsonl", &pair, false), Data::Pairs(c) if c.len() == 2));
        assert!(
            matches!(read("a.jsonl", r#"{"prompt": "a"}"#, true), Data::Prompts(p) if p.len() == 1)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A row is one line from its start. Only its answer and the line break
    /// after it count, and the rest of the row is padding.
    #[test]
    fn a_row_is_a_line_and_counts_its_answer() {
        // A letter of two bytes, Windows line ends, a blank line and spaces
        // around the parts. The answer starts after the first separator.
        let text = "äb >  c \r\n\r\na > b > c";
        let lines = Lines::cut(text, " > ", 9).unwrap();
        assert_eq!(lines.text, "äb > c\na > b > c\n");
        let vocab = Vocab::new([lines.text.as_str()]);
        let rows = lines.rows(&vocab);
        assert_eq!((rows.len(), rows.counts()), (2, (7 + 10, 2 + 6)));
        let b = rows.batch(&[0, 1], 9);
        let text = |v: &[f64]| vocab.decode(&v.iter().map(|&k| k as u32).collect::<Vec<_>>());
        assert_eq!(text(&b.idx), "äb > c\n\n\na > b > c");
        assert_eq!(text(&b.tgt), "b > c\n\n\n\n > b > c\n");
        let mask: String = (b.mask.unwrap().iter()).map(|m| m.to_string()).collect();
        assert_eq!(mask, "000011000000111111");
    }

    #[test]
    fn a_line_that_is_no_example_is_an_error() {
        for (text, want) in [
            (
                "a > b\n\nc\n",
                "3: no \" > \" between a question and its answer",
            ),
            ("a > b\nc > \n", "2: no answer after \" > \""),
            (" > b\n", "1: no question before \" > \""),
            ("\n \n", " no lines with a question and its answer"),
            (
                "a > b\nab > cd\na > bc\n",
                "2: the longest line has 7 characters, but the third value of `lines` is 6, set it to at least 7",
            ),
        ] {
            assert_eq!(Lines::cut(text, " > ", 6).unwrap_err(), want, "{text:?}");
        }
    }
}
