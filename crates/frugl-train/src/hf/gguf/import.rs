//! The other way: a GGUF file as the files of Hugging Face that frugl trains
//! from. The weights stay where they are. The index of the folder names the
//! GGUF file, and [`tensors`] says for each tensor of Hugging Face where its
//! values are there. Each change that llama.cpp made is taken back on reading.

use super::families;
use super::*;
use crate::json::quote;
use crate::quantized::Packed;
use crate::safetensors::{SafeTensors, TensorInfo};
use frugl_plan::quantizable;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufReader, Read};
use std::ops::Range;
use std::path::PathBuf;

/// The files that [`import_gguf`] writes.
const FILES: [&str; 4] = [
    "model.safetensors.index.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// The file for the params of a [`ternary::Basis`].
const BASIS: &str = "basis.safetensors";

/// Makes the folder `dir` one that frugl trains from: a `config.json`, a
/// `tokenizer.json` and a `tokenizer_config.json` with the chat template, made
/// from the header of the GGUF file `path`, and an index that names the file.
/// The file gets a second name in the folder, which takes no space. Fails if one
/// of the files is there with another content or one that would say otherwise. The
/// layers that only guess further tokens are left out, as they are for a model of
/// Hugging Face.
pub fn import_gguf(path: &Path, dir: &Path) -> Result<(), String> {
    let whole = Whole::open(path)?;
    families::checked(&whole.head).map_err(|e| format!("{}: {e}", path.display()))?;
    into_folder(&whole, path, dir)
}

/// [`import_gguf`] for the model `whole` of the file `path`, of any architecture
/// that has a reader.
pub(super) fn into_folder(whole: &Whole, path: &Path, dir: &Path) -> Result<(), String> {
    let others = [
        "model.safetensors",
        "chat_template.jinja",
        "generation_config.json",
    ];
    let there = |f: &str| {
        Err(format!(
            "{} is there already and is of another model. Give -o a new folder, such as \
             my-model/chat.frugl",
            dir.join(f).display()
        ))
    };
    if let Some(f) = others.iter().find(|f| dir.join(f).exists()) {
        return there(f);
    }
    let err = |e: String| format!("{}: {e}", path.display());
    let model = families::read(&whole.head).map_err(err)?;
    let tokenizer = tokenizer::json(&whole.head).map_err(err)?;
    let tokenizer_config = tokenizer::config(&whole.head).map_err(err)?;
    let basis = ternary::Basis::read(&whole.head).map_err(err)?;
    let basis = basis.map(|b| b.file()).transpose().map_err(err)?;
    let mut map = Vec::new();
    for (part, file) in whole.parts.iter().enumerate() {
        let name = name(file);
        for t in tensors(&whole.head, &model.wants, part).map_err(err)? {
            map.push(format!("{}: {}", quote(&t.name), quote(&name)));
        }
    }
    if let Some((names, _)) = &basis {
        map.extend((names.iter()).map(|n| format!("{}: {}", quote(n), quote(BASIS))));
    }
    let index = format!("{{\"weight_map\": {{\n{}\n}}}}\n", map.join(",\n"));
    let texts = [&index, &model.config, &tokenizer, &tokenizer_config];
    let basis = basis.as_ref().map(|(_, bytes)| (&BASIS, &bytes[..]));
    let files = || (FILES.iter().zip(texts.map(|t| t.as_bytes()))).chain(basis);
    // A second program for the same file finds them all.
    for (f, text) in files() {
        match std::fs::read(dir.join(f)) {
            Ok(old) if old != text => return there(f),
            _ => {}
        }
    }
    let mut made = Vec::new();
    let write = |made: &mut Vec<PathBuf>| {
        for file in &whole.parts {
            let to = dir.join(name(file));
            if to.exists() {
                if same_file(file, &to) || same_start(file, &to).map_err(err)? {
                    continue;
                }
                return Err(format!(
                    "{} is there already and is another file. Give -o a new folder",
                    to.display()
                ));
            }
            let own = std::fs::canonicalize(file).map_err(|e| err(io_message(&e)))?;
            link(&own, &to).map_err(|e| format!("{}: {}", to.display(), io_message(&e)))?;
            made.push(to);
        }
        for (name, text) in files().filter(|f| !dir.join(f.0).exists()) {
            crate::write_own(&dir.join(name), text)?;
            made.push(dir.join(name));
        }
        Ok(())
    };
    // A part of them would stop the next try with another file.
    write(&mut made).inspect_err(|_| {
        for f in &made {
            let _ = std::fs::remove_file(f);
        }
    })
}

/// The GGUF file whose weights the program in the folder `dir` reads, or one of
/// them of a model in several.
pub fn gguf_in(dir: &Path) -> Option<PathBuf> {
    let bytes = std::fs::read(dir.join(FILES[0])).ok()?;
    let map = crate::safetensors::parse_index(&bytes).ok()?;
    let mut files = map.into_iter().map(|(_, f)| f);
    Some(dir.join(files.find(|f| f.ends_with(".gguf"))?))
}

/// The files of the model that the GGUF file `path` is or is a part of, in their
/// order. llama.cpp takes the first.
pub fn gguf_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    Ok(Whole::open(path)?.parts)
}

/// Gives the file `own` the name `to` too. Linux allows no second name for a
/// file of another user, as those of the Ollama service are, nor one on another
/// disk, so it is a symbolic link then, and a copy where there are none.
fn link(own: &Path, to: &Path) -> std::io::Result<()> {
    if std::fs::hard_link(own, to).is_ok() {
        return Ok(());
    }
    #[cfg(unix)]
    return std::os::unix::fs::symlink(own, to);
    #[cfg(not(unix))]
    std::fs::copy(own, to).map(|_| ())
}

/// Whether the file `b` is a copy of `a`, as far as its size and its first MiB
/// say, which have the header or most of it.
fn same_start(a: &Path, b: &Path) -> Result<bool, String> {
    let start = |p: &Path| {
        let file = File::open(p)?;
        let len = file.metadata()?.len();
        let mut bytes = Vec::new();
        file.take(1 << 20).read_to_end(&mut bytes)?;
        Ok((len, bytes))
    };
    let (a, b): (std::io::Result<_>, std::io::Result<_>) = (start(a), start(b));
    let err = |e: std::io::Error| io_message(&e);
    Ok(a.map_err(err)? == b.map_err(err)?)
}

/// Makes the program `src`, which stores its frozen params in q4, keep them as
/// the GGUF file has them that [`import_gguf`] put into `dir`: those in blocks
/// of 4 bits in k4, those in others in q8 and those in no blocks in bf16. `None`
/// if the file has no blocks at all.
pub fn store_as_gguf(src: &str, dir: &Path) -> Result<Option<String>, String> {
    let inner = |e: &str| format!("internal error: {e}");
    let m = frugl_front::compile(src).map_err(|_| inner("the program does not compile"))?;
    let train = m.train.as_ref().ok_or_else(|| inner("it does not train"))?;
    let st = SafeTensors::open_index(&dir.join(FILES[0]))?;
    let kinds: HashMap<&str, Vec<Stored>> = (st.tensors.iter())
        .map(|t| (&t.name[..], kinds_of(t)))
        .collect();
    let (mut four, mut eight, mut floats) = (false, Vec::new(), Vec::new());
    for (p, ok) in m
        .graph
        .params
        .iter()
        .zip(quantizable(&m.graph, DType::Q4, true))
    {
        if !ok || !train.frozen.contains(&p.name) {
            continue;
        }
        let from = train.tensors.iter().find(|t| t.0 == p.name);
        let from = from.map_or(&p.name, |t| &t.1);
        let (names, _) = frugl_front::tensor_names(from, &p.ty.shape)?;
        let kinds: Vec<Stored> = (names.iter())
            .filter_map(|n| kinds.get(&n[..]))
            .flatten()
            .copied()
            .collect();
        if kinds.is_empty() {
            continue;
        }
        let float = |k: &Stored| matches!(k, Stored::F32 | Stored::F16 | Stored::Bf16);
        if kinds.iter().all(float) {
            floats.push(&p.name[..]);
        } else if (kinds.iter()).all(|k| {
            matches!(
                k,
                Stored::Q4_0
                    | Stored::Q4_1
                    | Stored::Q4K
                    | Stored::Q1_0
                    | Stored::Q2_0
                    | Stored::Pq2_0
                    | Stored::Ptq1_0
            )
        }) {
            four = true;
        } else {
            eight.push(&p.name[..]);
        }
    }
    if !four && eight.is_empty() {
        return Ok(None);
    }
    let line = src.lines().find(|l| l.starts_with("  store "));
    let line = line.ok_or_else(|| inner("the program has no `store`"))?;
    let clause = line.split(';').next().unwrap_or(line);
    let mut except: Vec<&str> = (clause.split_once(" except "))
        .map_or(Vec::new(), |(_, names)| names.split(", ").collect());
    except.extend(floats);
    let list = |word: &str, names: &[&str]| match names {
        [] => String::new(),
        names => format!("{word}{}", names.join(", ")),
    };
    let except = list(" except ", &except);
    let store = match four {
        true => format!("k4 for frozen{except}{}", list(", q8 for ", &eight)),
        false => format!("q8 for frozen{except}"),
    };
    let new = format!(
        "{:39} // as the GGUF file has them",
        format!("  store     {store};")
    );
    Ok(Some(src.replacen(line, &new, 1)))
}

/// Makes the program `src` keep the frozen norms in f32 that bf16 does not hold.
/// Some models scale by `1 + w` and the GGUF file has the sum, so a sum near 0
/// needs more digits of `w` than bf16 has.
pub fn keep_norms(src: &str, dir: &Path) -> Result<String, String> {
    let inner = |e: &str| format!("internal error: {e}");
    let m = frugl_front::compile(src).map_err(|_| inner("the program does not compile"))?;
    let train = m.train.as_ref().ok_or_else(|| inner("it does not train"))?;
    let mut st = SafeTensors::open_index(&dir.join(FILES[0]))?;
    let mut exact = Vec::new();
    for p in (m.graph.params.iter()).filter(|p| train.frozen.contains(&p.name)) {
        let from = train.tensors.iter().find(|t| t.0 == p.name);
        let from = from.map_or(&p.name, |t| &t.1);
        for name in frugl_front::tensor_names(from, &p.ty.shape)?.0 {
            let Some(t) = st.get(&name).cloned() else {
                continue;
            };
            let Some(Packed::Gguf(kept)) = t.packed.as_deref() else {
                continue;
            };
            let Some(value) = kept.change.value else {
                continue;
            };
            // Rounding a value itself to bf16 is off by a 512th at most.
            let lost = |&w: &f32| {
                let (was, now) = (value.there(w), value.there(bf16_to_f32(to_bf16(w))));
                (was - now).abs() > was.abs() / 256.0
            };
            if st.read(&t)?.iter().any(lost) {
                exact.push(&p.name[..]);
                break;
            }
        }
    }
    let line = src.lines().find(|l| l.starts_with("  store "));
    let (Some(line), false) = (line, exact.is_empty()) else {
        return Ok(src.into());
    };
    let (clause, rest) = line.split_once(';').unwrap_or((line, ""));
    let new = format!(
        "{clause}, f32 for {}; {}",
        exact.join(", "),
        rest.trim_start()
    );
    Ok(src.replacen(line, &new, 1))
}

/// The name that `file` gets next to the program. Those of Ollama are named by
/// their hash.
fn name(file: &Path) -> String {
    match file.extension() {
        // The index names only files that end in small letters.
        Some(e) if e == "gguf" => {
            (file.file_name().unwrap_or_default().to_string_lossy()).into_owned()
        }
        _ => "model.gguf".into(),
    }
}

/// How the values of `t` are in a GGUF file, or of each matrix that it is made of.
fn kinds_of(t: &TensorInfo) -> Vec<Stored> {
    match t.packed.as_deref() {
        Some(Packed::Gguf(kept)) => vec![kept.kind],
        Some(Packed::Stack(parts)) => parts.iter().flat_map(kinds_of).collect(),
        _ => Vec::new(),
    }
}

/// Whether the paths `a` and `b` name one file.
fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let id = |p: &Path| std::fs::metadata(p).ok().map(|m| (m.dev(), m.ino()));
        if id(a).is_some() && id(a) == id(b) {
            return true;
        }
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// The GGUF file `path` under Hugging Face's names, to read its values. Of a
/// model in several files, those of this one.
pub(crate) fn open_gguf(path: &Path) -> Result<SafeTensors<File>, String> {
    let whole = Whole::open(path)?;
    let model = families::read(&whole.head)?;
    let part = (whole.parts.iter()).position(|p| p == path).unwrap_or(0);
    let mut st = SafeTensors::raw(File::open(path).map_err(|e| io_message(&e))?);
    st.tensors = tensors(&whole.head, &model.wants, part)?;
    st.metadata = families::qwen4exp::hash(&whole.head);
    Ok(st)
}

/// How the values of a tensor of Hugging Face are in a GGUF file.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Kept {
    kind: Stored,
    change: Change,
}

impl Kept {
    /// The bytes of a row of `n` values.
    pub(crate) fn bytes(&self, n: usize) -> usize {
        self.kind.bytes(n)
    }

    /// The values of the bytes `b` of a row that llama.cpp did not change.
    pub(crate) fn values(&self, b: &[u8]) -> Vec<f32> {
        self.kind.values(b)
    }
}

/// The rows `rows` of `t`, which is in a GGUF file as `kept` says. A tensor of
/// one axis is one row.
pub(crate) fn rows<R: Read + Seek>(
    st: &mut SafeTensors<R>,
    t: &TensorInfo,
    kept: &Kept,
    rows: Range<usize>,
) -> Result<Vec<f32>, String> {
    let Kept { kind, change } = kept;
    if t.shape.len() < 2 {
        let all = t.shape.iter().product();
        let bytes = st.part(t, 0..kind.bytes(all))?;
        return Ok(change.undo(kind.values(&bytes)));
    }
    let cols = t.shape[t.shape.len() - 1];
    if change.turned.is_some() {
        // A row is in all of its rows there. The matrices are small.
        let all = kind.bytes(t.shape.iter().product());
        let x = change.undo(kind.values(&st.part(t, 0..all)?));
        return Ok(x[rows.start * cols..rows.end * cols].to_vec());
    }
    let size = kind.bytes(cols);
    let bytes = match &change.rows {
        None => st.part(t, rows.start * size..rows.end * size)?,
        Some(order) => {
            let from = &order.inverse().0[rows];
            let mut bytes = Vec::with_capacity(from.len() * size);
            // Rows that follow one another there are read at once.
            for run in from.chunk_by(|a, b| a + 1 == *b) {
                bytes.extend(st.part(t, run[0] * size..(run[0] + run.len()) * size)?);
            }
            bytes
        }
    };
    let rest = Change {
        rows: None,
        ..change.clone()
    };
    Ok(rest.undo(kind.values(&bytes)))
}

/// A model in one GGUF file or in several.
pub(super) struct Whole {
    /// The metadata of the first file and the tensors of all.
    pub head: Head,
    /// The files in their order.
    pub parts: Vec<PathBuf>,
}

impl Whole {
    /// The model that the file `path` is or is a part of.
    pub fn open(path: &Path) -> Result<Whole, String> {
        let (mut head, _) = Head::open(path)?;
        let count = head.count("split.count").unwrap_or(1);
        if count < 2 {
            let parts = vec![path.to_path_buf()];
            return Ok(Whole { head, parts });
        }
        // `llama-gguf-split` names them `NAME-00001-of-00003.gguf`, and llama.cpp
        // finds them by that.
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let own = head.count("split.no")?.saturating_add(1);
        let end = |n: u64| format!("-{n:05}-of-{count:05}.gguf");
        let Some(base) = name.strip_suffix(&end(own)).filter(|_| count < 100_000) else {
            return Err(format!(
                "{}: it is part {own} of {count} of a model. Give it back its name, which ends in \
                 `{}`, and put the other parts next to it",
                path.display(),
                end(own)
            ));
        };
        let parts: Vec<PathBuf> = (1..=count)
            .map(|n| path.with_file_name(format!("{base}{}", end(n))))
            .collect();
        let mut tensors = HashMap::new();
        for (k, part) in parts.iter().enumerate() {
            let (h, _) = Head::open(part)?;
            for (name, mut t) in h.tensors {
                if tensors.contains_key(&name) {
                    return Err(format!(
                        "{}: `{name}` is in another part of the model too",
                        part.display()
                    ));
                }
                t.part = k;
                tensors.insert(name, t);
            }
            head.floats.extend(h.floats);
            if k == 0 {
                head.meta = h.meta;
            }
        }
        head.tensors = tensors;
        Ok(Whole { head, parts })
    }
}

/// The start of a GGUF file.
pub(super) struct Head {
    /// The metadata, with numbers of f32 as the shortest text of their value.
    pub meta: HashMap<String, Json>,
    pub tensors: HashMap<String, Info>,
    /// The values of the few tensors that say what a config does.
    pub floats: HashMap<String, Vec<f32>>,
    /// The metadata that a reader asked for. What is left says something that the
    /// model would do and the program would not (see [`families::read`]).
    pub asked: RefCell<HashSet<String>>,
}

/// Where a tensor is and how it is stored.
pub(super) struct Info {
    /// The outermost axis first.
    pub shape: Vec<usize>,
    pub kind: Stored,
    /// Where its data starts in the file.
    pub start: u64,
    /// The file that has it, of a model in several.
    pub part: usize,
}

impl Head {
    pub fn open(path: &Path) -> Result<(Head, File), String> {
        let err = |e: String| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(|e| err(io_message(&e)))?;
        let len = file.metadata().map_err(|e| err(io_message(&e)))?.len();
        let mut head = Head::read(BufReader::new(&file), len).map_err(err)?;
        for (name, t) in (head.tensors.iter()).filter(|t| families::says(t.0)) {
            let mut bytes = vec![0; t.kind.bytes(t.shape.iter().product())];
            crate::sys::read_exact_at(&file, &mut bytes, t.start)
                .map_err(|e| err(io_message(&e)))?;
            head.floats.insert(name.clone(), t.kind.values(&bytes));
        }
        Ok((head, file))
    }

    fn read(file: impl Read, len: u64) -> Result<Head, String> {
        let mut r = Reader { file, left: len };
        if r.take::<4>()? != *b"GGUF" {
            return Err("it is not a GGUF file".into());
        }
        let version = r.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(format!(
                "it is a GGUF file of version {version}. frugl reads 2 and 3"
            ));
        }
        let (tensors, entries) = (r.u64()?, r.u64()?);
        let mut meta = HashMap::new();
        for _ in 0..entries {
            let key = r.string()?;
            let kind = r.u32()?;
            let value = r.value(kind)?;
            if meta.contains_key(&key) {
                return Err(format!("the file has `{key}` twice"));
            }
            meta.insert(key, value);
        }
        let align = match meta.get("general.alignment").map(Json::as_u64) {
            None => ALIGN as u64,
            Some(Some(n)) if n > 0 => n,
            Some(_) => return Err("`general.alignment` is not above 0".into()),
        };
        let mut infos = Vec::new();
        for _ in 0..tensors {
            let name = r.string()?;
            let axes = r.u32()?;
            if !(1..=4).contains(&axes) {
                return Err(format!("`{name}` has {axes} axes, and ggml has 1 to 4"));
            }
            let mut shape = (0..axes)
                .map(|_| {
                    let n = usize::try_from(r.u64()?);
                    n.map_err(|_| format!("`{name}` has an axis that is too large"))
                })
                .collect::<Result<Vec<_>, String>>()?;
            // Some tools write four axes for all tensors, the outer ones of 1.
            while shape.len() > 1 && shape.last() == Some(&1) {
                shape.pop();
            }
            if shape.contains(&0) {
                return Err(format!("`{name}` has an axis of 0"));
            }
            shape.reverse();
            infos.push((name, shape, r.u32()?, r.u64()?));
        }
        let data = (len - r.left).next_multiple_of(align);
        let (mut tensors, mut all) = (HashMap::new(), 0u64);
        for (name, shape, kind, offset) in infos {
            let Some(kind) = Stored::of(kind) else {
                return Err(format!(
                    "`{name}` is stored in a way that frugl does not read, ggml's type {kind}. \
                     Take the file of the model in bf16, f16 or Q8_0"
                ));
            };
            let elems = shape.iter().try_fold(1usize, |n, &m| n.checked_mul(m));
            // So that their bytes fit in a `usize`, also in one of 32 bits.
            let elems = elems.filter(|&n| n < usize::MAX / 16);
            if shape.last().unwrap_or(&1) % kind.block() != 0 {
                return Err(format!("the rows of `{name}` are not whole blocks"));
            }
            let end =
                elems.and_then(|n| (data.checked_add(offset)?).checked_add(kind.bytes(n) as u64));
            // Nor do they share bytes, so the model is no larger than the file.
            all = all.saturating_add(elems.map_or(0, |n| kind.bytes(n) as u64));
            if end.is_none_or(|end| end > len) || all > len {
                return Err(format!("the file ends before `{name}` does"));
            }
            let start = data + offset;
            let part = 0;
            if tensors.contains_key(&name) {
                return Err(format!("the file has `{name}` twice"));
            }
            tensors.insert(
                name,
                Info {
                    shape,
                    kind,
                    start,
                    part,
                },
            );
        }
        let floats = HashMap::new();
        Ok(Head {
            meta,
            tensors,
            floats,
            asked: RefCell::default(),
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&Info, String> {
        (self.tensors.get(name)).ok_or_else(|| format!("the file has no `{name}`"))
    }

    /// What the file divides the frequencies of RoPE by, if it says so.
    pub fn freqs(&self) -> Option<&[f32]> {
        self.asked.borrow_mut().insert(families::ROPE_FREQS.into());
        self.floats.get(families::ROPE_FREQS).map(|f| &f[..])
    }

    pub fn get(&self, key: &str) -> Result<&Json, String> {
        self.asked.borrow_mut().insert(key.into());
        (self.meta.get(key)).ok_or_else(|| format!("the file has no `{key}`"))
    }

    pub fn count(&self, key: &str) -> Result<u64, String> {
        (self.get(key)?.as_u64()).ok_or_else(|| format!("`{key}` is not a whole number"))
    }

    /// llama.cpp's name of the architecture.
    pub fn arch(&self) -> &str {
        let arch = self.meta.get("general.architecture");
        arch.and_then(Json::as_str).unwrap_or_default()
    }

    pub fn list(&self, key: &str) -> Result<&[Json], String> {
        match self.get(key)? {
            Json::Arr(list) => Ok(list),
            _ => Err(format!("`{key}` is not an array")),
        }
    }
}

/// The bytes of a file from its start.
struct Reader<R> {
    file: R,
    left: u64,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, n: u64) -> Result<Vec<u8>, String> {
        // Before memory for them is taken.
        self.left = (self.left.checked_sub(n)).ok_or("the file ends in its header")?;
        let mut bytes = vec![0; n as usize];
        (self.file.read_exact(&mut bytes)).map_err(|e| io_message(&e))?;
        Ok(bytes)
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.left = (self.left.checked_sub(N as u64)).ok_or("the file ends in its header")?;
        let mut bytes = [0; N];
        (self.file.read_exact(&mut bytes)).map_err(|e| io_message(&e))?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.take().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, String> {
        self.take().map(u64::from_le_bytes)
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        String::from_utf8(self.bytes(n)?).map_err(|_| "a string is not UTF-8".into())
    }

    /// A metadata value of the type `kind`.
    fn value(&mut self, kind: u32) -> Result<Json, String> {
        if kind != 9 {
            return self.scalar(kind);
        }
        let (kind, n) = (self.u32()?, self.u64()?);
        (0..n)
            .map(|_| self.scalar(kind))
            .collect::<Result<_, _>>()
            .map(Json::Arr)
    }

    fn scalar(&mut self, kind: u32) -> Result<Json, String> {
        Ok(Json::Num(match kind {
            0 => u8::from_le_bytes(self.take()?).to_string(),
            1 => i8::from_le_bytes(self.take()?).to_string(),
            2 => u16::from_le_bytes(self.take()?).to_string(),
            3 => i16::from_le_bytes(self.take()?).to_string(),
            4 => self.u32()?.to_string(),
            5 => i32::from_le_bytes(self.take()?).to_string(),
            6 => f32::from_le_bytes(self.take()?).to_string(),
            7 => return Ok(Json::Bool(self.take()? != [0])),
            8 => return self.string().map(Json::Str),
            10 => self.u64()?.to_string(),
            11 => i64::from_le_bytes(self.take()?).to_string(),
            12 => f64::from_le_bytes(self.take()?).to_string(),
            _ => return Err(format!("the metadata has a value of type {kind}")),
        }))
    }
}

/// A tensor of Hugging Face's file and where the GGUF file has it.
pub(super) struct Placed {
    pub piece: Piece,
    /// The tensor that has it and the shape of that one.
    pub gguf: String,
    pub whole: Vec<usize>,
    /// The values of that tensor before it.
    pub before: usize,
}

/// Where the file with the head `h` has the parts of `w`. Files from before
/// November 2026 have the two parts of a matrix of a Gated DeltaNet, and of the
/// streams of a Qwen 4, as two tensors.
pub(super) fn placed(h: &Head, w: Want) -> Vec<Placed> {
    let split = [
        ("attn_qkv_gate", ["attn_qkv", "attn_gate"]),
        ("ssm_beta_alpha", ["ssm_beta", "ssm_alpha"]),
        ("hc_attn_down_inject", ["hc_attn_down", "hc_attn_inject"]),
        ("hc_ffn_down_inject", ["hc_ffn_down", "hc_ffn_inject"]),
    ];
    let split =
        (split.iter()).find(|(name, _)| w.gguf.contains(name) && !h.tensors.contains_key(&w.gguf));
    let mut before = 0;
    (w.parts.into_iter().enumerate())
        .map(|(i, piece)| match split {
            Some((one, two)) => Placed {
                gguf: w.gguf.replace(one, two[i]),
                whole: piece.shape.clone(),
                before: 0,
                piece,
            },
            None => {
                let at = before;
                before += piece.shape.iter().product::<usize>();
                Placed {
                    gguf: w.gguf.clone(),
                    whole: w.shape.clone(),
                    before: at,
                    piece,
                }
            }
        })
        .collect()
}

/// The tensors of the file `part` of a model that is made as `wants` says,
/// under Hugging Face's names. Fails if one is missing or one of the file is
/// not among them.
fn tensors(h: &Head, wants: &[Want], part: usize) -> Result<Vec<TensorInfo>, String> {
    let mut left: HashSet<&str> = h.tensors.keys().map(|k| &k[..]).collect();
    let basis = ternary::Basis::read(h)?;
    let mut out = Vec::new();
    for w in wants {
        for p in placed(h, w.clone()) {
            let t = h.tensor(&p.gguf)?;
            left.remove(&p.gguf[..]);
            if t.shape != p.whole {
                return Err(format!(
                    "`{}` is {:?}, and the metadata gives it {:?}",
                    p.gguf, t.shape, p.whole
                ));
            }
            if t.part != part {
                continue;
            }
            let cols = match &basis {
                Some(basis) => basis.cols(&p, t.kind)?,
                None => p.piece.change.cols.clone(),
            };
            let Piece { hf, shape, change } = p.piece;
            let change = Change { cols, ..change };
            let start = t.start + t.kind.bytes(p.before) as u64;
            let end = start + t.kind.bytes(shape.iter().product()) as u64;
            let kept = Kept {
                kind: t.kind,
                change,
            };
            let packed = Packed::Gguf(kept);
            out.push(TensorInfo::packed(hf, shape, start..end, packed));
        }
    }
    let arch = h.arch();
    let unused = |name: &&str| !families::is_unused(h, name);
    match left.into_iter().filter(unused).min() {
        Some(name) => Err(format!("`{name}` is not a tensor of a `{arch}` model")),
        None => Ok(out),
    }
}
