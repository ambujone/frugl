//! Safetensors files, the format of Hugging Face model weights.
//!
//! A safetensors file starts with the length of its header as a
//! little-endian `u64`, then the header, a JSON object, then the tensor
//! data. The header maps each tensor's name to its dtype, its shape and
//! the byte range of its row-major little-endian values in the data, and
//! may hold a `__metadata__` object of string values. The ranges cover
//! the data with no gaps or overlaps. frugl reads f32, f16 and bf16
//! tensors and those of [`crate::quantized`] as f32 and writes f32.
//!
//! A model too large for one file comes in several, with an index such
//! as `model.safetensors.index.json`: a JSON object whose `weight_map`
//! maps each tensor's name to the file that holds it, in the directory of
//! the index.

use crate::json::{Json, quote};
use crate::native::Fnv;
use crate::quantized::{self, Packed};
pub use frugl_interp::f16_to_f32;
use frugl_interp::to_bf16;
use frugl_ir::DType;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};

/// The largest header the safetensors library reads.
const MAX_HEADER: u64 = 100_000_000;

/// The key of the header's metadata.
const METADATA: &str = "__metadata__";

/// The `__metadata__` of a header: names and values in header order.
pub type Metadata = Vec<(String, String)>;

/// One tensor of a safetensors file.
#[derive(Clone, PartialEq, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// The dtype as safetensors names it, such as `F32` or `BF16`.
    pub dtype: String,
    pub shape: Vec<usize>,
    /// The file that holds the tensor, an index into the files.
    file: usize,
    /// The byte range of the values in the data.
    start: u64,
    end: u64,
    /// How the bytes stand for the values if they are quantized. The dtype
    /// is then F32, that of the values, and the shape is theirs too.
    pub(crate) packed: Option<Box<Packed>>,
}

/// A safetensors file open for reading, or the files of an index.
pub struct SafeTensors<R> {
    /// Each file with where its data starts.
    files: Vec<(R, u64)>,
    /// The name of each file and what its download takes, if some of them come
    /// from [`Files`] when their values are read.
    pub(crate) later: Vec<(String, u64)>,
    pub metadata: Metadata,
    /// The tensors in the order of the header or of the index.
    pub tensors: Vec<TensorInfo>,
    /// The memory that [`SafeTensors::read_pieces`] reads values to, kept if
    /// it is large. A new one for each tensor would take as long as reading
    /// them.
    values: Vec<f32>,
    /// The same for bf16 and f16 values.
    bits: Vec<u16>,
}

impl TensorInfo {
    /// The bytes of its values in the file.
    pub(crate) fn file_bytes(&self) -> u64 {
        match self.packed.as_deref() {
            Some(Packed::Stack(parts)) => parts.iter().map(TensorInfo::file_bytes).sum(),
            _ => self.end - self.start,
        }
    }

    /// A tensor of f32 values whose bytes `place` of a file that
    /// [`SafeTensors::raw`] opens stand for them as `packed` says.
    pub(crate) fn packed(
        name: String,
        shape: Vec<usize>,
        place: std::ops::Range<u64>,
        packed: Packed,
    ) -> TensorInfo {
        TensorInfo {
            name,
            dtype: "F32".into(),
            shape,
            file: 0,
            start: place.start,
            end: place.end,
            packed: Some(Box::new(packed)),
        }
    }

    /// An f32 tensor whose values start at byte `at` of a file that
    /// [`SafeTensors::raw`] opens. Moves `at` to the byte after them, or
    /// gives `None` if no file is that large.
    pub(crate) fn f32(name: &str, shape: Vec<usize>, at: &mut u64) -> Option<TensorInfo> {
        let bytes = (shape.iter()).try_fold(4u64, |n, &d| n.checked_mul(d as u64))?;
        let start = *at;
        *at = start.checked_add(bytes)?;
        Some(TensorInfo {
            name: name.to_string(),
            dtype: "F32".into(),
            shape,
            file: 0,
            start,
            end: *at,
            packed: None,
        })
    }
}

/// Whether the first 9 bytes of a file are the start of a safetensors file.
pub fn is_safetensors(head: &[u8]) -> bool {
    head.len() >= 9
        && head[8] == b'{'
        && u64::from_le_bytes(head[..8].try_into().unwrap()) <= MAX_HEADER
}

/// The bytes of one value of `dtype`, for the dtypes of the safetensors
/// library that take whole bytes.
fn dtype_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" | "C64" => 8,
        _ => return None,
    })
}

impl SafeTensors<std::fs::File> {
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        SafeTensors::stored(path)?.joined()
    }

    /// The file at `path` with the tensors as its header lists them, or as Hugging
    /// Face names those of a GGUF file.
    pub(crate) fn stored(path: &std::path::Path) -> Result<Self, String> {
        if path.extension().is_some_and(|e| e == "gguf") {
            return crate::hf::open_gguf(path);
        }
        let file = std::fs::File::open(path).map_err(|e| crate::io_message(&e))?;
        let len = file.metadata().map_err(|e| crate::io_message(&e))?.len();
        SafeTensors::header(file, len)
    }

    /// Opens the files that the safetensors index at `path` names. The
    /// tensors take the order of the index, and the metadata is that of
    /// the files, the first file's value for a key that several give.
    pub fn open_index(path: &std::path::Path) -> Result<Self, String> {
        SafeTensors::open_later(path, None)
    }

    /// As [`SafeTensors::open_index`], but `from` gives the header of a file
    /// that is not here.
    pub(crate) fn open_later(
        path: &std::path::Path,
        from: Option<&dyn Files>,
    ) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| crate::io_message(&e))?;
        let map = parse_index(&bytes)?;
        let dir = path.parent().unwrap_or(std::path::Path::new("."));
        let names = files_of(&map);
        let (mut shards, mut later) = (Vec::with_capacity(names.len()), Vec::new());
        for f in &names {
            let at = dir.join(f);
            let shard = match from.filter(|_| !at.exists()) {
                None if !at.exists() => return Err(missing(dir, f)),
                None => {
                    later.push((f.to_string(), 0));
                    SafeTensors::stored(&at)
                }
                Some(from) => {
                    let (file, len) = from.head(f)?;
                    later.push((f.to_string(), len));
                    SafeTensors::header(file, len)
                }
            };
            shards.push(shard.map_err(|e| format!("{f}: {e}"))?);
        }
        // A search of the lists for each tensor would take minutes for an
        // index of 200,000.
        let place: HashMap<&str, usize> = names.iter().enumerate().map(|(k, &f)| (f, k)).collect();
        let held: Vec<HashMap<&str, &TensorInfo>> = (shards.iter())
            .map(|s| s.tensors.iter().map(|t| (t.name.as_str(), t)).collect())
            .collect();
        let mut tensors = Vec::with_capacity(map.len());
        for (name, f) in &map {
            let k = place[f.as_str()];
            let t = held[k]
                .get(name.as_str())
                .ok_or_else(|| format!("{f} has no `{name}`, which the index puts there"))?;
            tensors.push(TensorInfo {
                file: k,
                ..(*t).clone()
            });
        }
        let index: HashMap<&str, &str> = map.iter().map(|(n, f)| (&**n, &**f)).collect();
        let mut st = SafeTensors::of(Vec::with_capacity(shards.len()), Vec::new(), tensors);
        for (shard, f) in shards.into_iter().zip(names) {
            let listed = |t: &&TensorInfo| index.get(&*t.name) == Some(&f);
            if let Some(t) = shard.tensors.iter().find(|t| !listed(t)) {
                return Err(format!(
                    "{f} holds `{}`, which the index does not list",
                    t.name
                ));
            }
            for (k, v) in shard.metadata {
                if st.meta(&k).is_none() {
                    st.metadata.push((k, v));
                }
            }
            st.files.extend(shard.files);
        }
        if later.iter().any(|f| f.1 > 0) {
            st.later = later;
        }
        st.joined()
    }

    /// The file that holds all of `t`, for a run that has one at a time.
    pub(crate) fn file_of(&self, t: &TensorInfo) -> Result<usize, String> {
        match t.packed.as_deref() {
            None | Some(Packed::PlusOne(_)) => Ok(t.file),
            Some(
                Packed::Mxfp4 { scales } | Packed::Mxfp8 { scales } | Packed::Fp8Rows { scales },
            ) if scales.file == t.file => Ok(t.file),
            _ => Err(format!(
                "`{}` is quantized. Get all files of such a model with `frugl download`",
                t.name
            )),
        }
    }

    /// Reads file `k` from `file` from now on. Gives the one before.
    pub(crate) fn replace(&mut self, k: usize, file: std::fs::File) -> std::fs::File {
        std::mem::replace(&mut self.files[k].0, file)
    }

    /// The same files for one of several threads that read them at once.
    fn reader(&self) -> SafeTensors<Reader<'_>> {
        let files = self.files.iter();
        let files = files.map(|(file, at)| (Reader { file, at: 0 }, *at));
        SafeTensors::of(files.collect(), Vec::new(), Vec::new())
    }

    /// The values `range` of `tensors`, tensors of these files that follow one
    /// another. Several threads can read at once.
    pub(crate) fn read_across(
        &self,
        tensors: &[TensorInfo],
        range: std::ops::Range<usize>,
    ) -> Result<Vec<f32>, String> {
        let mut st = self.reader();
        let (mut out, mut at) = (Vec::new(), 0);
        for t in tensors {
            let n = t.shape.iter().product::<usize>();
            let (from, to) = (range.start.max(at), range.end.min(at + n));
            if from < to {
                let mut part = st.read_range(t, from - at..to - at)?;
                match out.is_empty() {
                    true => out = part,
                    false => out.append(&mut part),
                }
            }
            at += n;
        }
        Ok(out)
    }

    /// Adds to `key` what tells these files from others: the size, the time
    /// of the last change and some of the bytes of each. Tools that copy or
    /// unpack a file set that time, so on Unix the one that only the system
    /// sets counts too.
    pub(crate) fn made_from(&self, key: &mut Fnv) -> std::io::Result<()> {
        (self.files.iter()).try_for_each(|(file, _)| version(file, key))
    }

    /// Adds to `key` which file holds `t` and, if it is on this computer, its
    /// version. That of the others is the model's.
    pub(crate) fn key_of(&self, t: &TensorInfo, key: &mut Fnv) -> Result<(), String> {
        let k = self.file_of(t)?;
        let (name, bytes) = &self.later[k];
        key.write(name.as_bytes());
        match bytes {
            0 => version(&self.files[k].0, key)
                .map_err(|e| format!("{name}: {}", crate::io_message(&e))),
            _ => Ok(()),
        }
    }

    /// The largest file and its bytes.
    pub(crate) fn largest(&self) -> Option<(std::fs::File, u64)> {
        let size = |f: &(std::fs::File, u64)| f.0.metadata().map_or(0, |m| m.len());
        let file = self.files.iter().max_by_key(|f| size(f))?;
        Some((file.0.try_clone().ok()?, size(file)))
    }

    /// File `k`, to read with [`SafeTensors::place`] beside these.
    pub(crate) fn file(&self, k: usize) -> std::io::Result<std::fs::File> {
        self.files[k].0.try_clone()
    }

    /// The files, to read with [`SafeTensors::place`].
    pub(crate) fn into_files(self) -> Vec<std::fs::File> {
        self.files.into_iter().map(|f| f.0).collect()
    }
}

/// Adds to `key` the size of `file`, the times of its last change and some of its
/// bytes.
fn version(file: &std::fs::File, key: &mut Fnv) -> std::io::Result<()> {
    let about = file.metadata()?;
    key.write(format!("{} {:?}", about.len(), about.modified()?).as_bytes());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        key.write(format!("{} {}", about.ctime(), about.ctime_nsec()).as_bytes());
    }
    let mut some = vec![0; about.len().min(1 << 16) as usize];
    let middle = (about.len() - some.len() as u64) / 2;
    crate::sys::read_exact_at(file, &mut some, middle)?;
    key.write(&some);
    Ok(())
}

/// Where the files of a model come from that are not on this computer, for a
/// run that has no room for all of them at once.
pub trait Files: Send + Sync {
    /// A file with only the header of `name`, and the bytes of all of `name`.
    fn head(&self, name: &str) -> Result<(std::fs::File, u64), String>;

    /// The whole file `name`. The one brought before is deleted first.
    fn bring(&self, name: &str) -> Result<std::fs::File, String>;

    /// The bytes `range` of `name`, at their place in a file that has nothing
    /// before them. The piece brought before is deleted first. The pieces of a
    /// file come in order and hold all of it.
    fn piece(&self, name: &str, range: std::ops::Range<u64>) -> Result<std::fs::File, String>;

    /// Checks the file whose last piece was brought.
    fn check(&self) -> Result<(), String>;

    /// The bytes on the disk that a run before left of files. [`Files::bring`]
    /// goes on with them or deletes them first.
    fn left(&self) -> u64;

    /// Deletes all that is left. No file is read any more.
    fn end(&self);

    /// What the files are of: the model and its version.
    fn model(&self) -> String;
}

/// A file that other threads read too, with a place of its own in it.
struct Reader<'a> {
    file: &'a std::fs::File,
    at: u64,
}

impl Read for Reader<'_> {
    /// Fills `buf`, since the ranges of tensors end within their file.
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        crate::sys::read_exact_at(self.file, buf, self.at)?;
        self.at += buf.len() as u64;
        Ok(buf.len())
    }
}

impl Seek for Reader<'_> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let SeekFrom::Start(at) = to else {
            return Err(std::io::ErrorKind::Unsupported.into());
        };
        self.at = at;
        Ok(at)
    }
}

/// The error of a command that reads the files of the index in `dir`, of which
/// `file` is not there. One of a model that frugl got was deleted after a run that
/// brings them one at a time.
fn missing(dir: &std::path::Path, file: &str) -> String {
    let mut names = dir.iter().rev().filter_map(|n| n.to_str());
    let next = match (names.next(), names.next(), names.next()) {
        (Some(name), Some(owner), Some("hf")) => format!(
            "`frugl train` brings the files of this model one at a time. For all of them run: \
             frugl download {owner}/{name}"
        ),
        _ => "The index names it, so put it next to it".into(),
    };
    format!("{file}: No such file or directory. {next}")
}

/// Whether the first bytes of a file are the start of a safetensors
/// index, a JSON object.
pub fn is_index(head: &[u8]) -> bool {
    head.trim_ascii_start().starts_with(b"{")
}

/// The files that the safetensors index `bytes` names, each once, in the
/// order of the index.
pub fn index_files(bytes: &[u8]) -> Result<Vec<String>, String> {
    let map = parse_index(bytes)?;
    Ok(files_of(&map).into_iter().map(String::from).collect())
}

/// The files of the tensors of an index, each once, in the order of the
/// index.
fn files_of(map: &[(String, String)]) -> Vec<&str> {
    let mut seen = HashSet::new();
    (map.iter().map(|(_, f)| f.as_str()))
        .filter(|&f| seen.insert(f))
        .collect()
}

/// The tensors of a safetensors index, each with the file that holds it,
/// in the order of the index. Each file must be in the directory of the
/// index, since frugl reads it there and `frugl new --job` copies it to a
/// place of the same name in another.
pub(crate) fn parse_index(bytes: &[u8]) -> Result<Vec<(String, String)>, String> {
    let bad = |e: String| format!("bad safetensors index: {e}");
    let index = Json::parse(bytes).map_err(bad)?;
    let Some(Json::Obj(map)) = index.get("weight_map") else {
        return Err(bad("no `weight_map` object".into()));
    };
    map.iter()
        .map(|(name, f)| match f {
            // Windows reads `c:x` as a file on drive C.
            Json::Str(f)
                if f.starts_with('.')
                    || f.contains(['/', '\\', ':'])
                    || !(f.ends_with(".safetensors") || f.ends_with(".gguf")) =>
            {
                Err(bad(format!(
                    "`{f}` is not a .safetensors or .gguf file next to it"
                )))
            }
            Json::Str(f) => Ok((name.clone(), f.clone())),
            _ => Err(bad(format!("the file of `{name}` is not a string"))),
        })
        .collect()
}

impl<R> SafeTensors<R> {
    fn of(files: Vec<(R, u64)>, metadata: Vec<(String, String)>, info: Vec<TensorInfo>) -> Self {
        SafeTensors {
            files,
            later: Vec::new(),
            metadata,
            tensors: info,
            values: Vec::new(),
            bits: Vec::new(),
        }
    }
}

impl<R: Read + Seek> SafeTensors<R> {
    /// The file `file` of another format, to read tensors that
    /// [`TensorInfo::f32`] gives.
    pub(crate) fn raw(file: R) -> Self {
        SafeTensors::of(vec![(file, 0)], Vec::new(), Vec::new())
    }

    /// Reads the header of the safetensors file `file` of `len` bytes.
    pub fn new(file: R, len: u64) -> Result<Self, String> {
        SafeTensors::header(file, len)?.joined()
    }

    /// The same files with each quantized matrix as one tensor.
    fn joined(mut self) -> Result<Self, String> {
        quantized::join(&self.metadata, &mut self.tensors)?;
        Ok(self)
    }

    fn header(mut file: R, len: u64) -> Result<Self, String> {
        let io = |e: std::io::Error| crate::io_message(&e);
        file.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut n = [0; 8];
        file.read_exact(&mut n)
            .map_err(|_| "not a safetensors file: shorter than 8 bytes")?;
        let n = u64::from_le_bytes(n);
        if n > MAX_HEADER {
            return Err(format!(
                "a safetensors header of {n} bytes, the most is {MAX_HEADER}. Is this a \
                 safetensors file?"
            ));
        }
        if 8 + n > len {
            return Err(format!(
                "a safetensors header of {n} bytes, but the file has {len} bytes"
            ));
        }
        let mut head = vec![0; n as usize];
        file.read_exact(&mut head).map_err(io)?;
        let (metadata, tensors) = parse_header(&head, len - 8 - n)?;
        Ok(SafeTensors::of(vec![(file, 8 + n)], metadata, tensors))
    }

    /// The file that holds `t`, an index into the files and where its
    /// values start in it.
    pub(crate) fn place(&self, t: &TensorInfo) -> (usize, u64) {
        (t.file, self.files[t.file].1 + t.start)
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The value of metadata `key`.
    pub fn meta(&self, key: &str) -> Option<&str> {
        let m = self.metadata.iter().find(|m| m.0 == key);
        m.map(|m| m.1.as_str())
    }

    /// Passes the values of `t`, a tensor of these files, to `f` in
    /// pieces, in order: bf16 values as they are, and others as f32, which
    /// holds f16 values exactly. No piece holds more than [`crate::READ`]
    /// bytes of the file, so a large tensor is never in memory whole.
    pub fn read_pieces(
        &mut self,
        t: &TensorInfo,
        mut f: impl FnMut(crate::Piece),
    ) -> Result<(), String> {
        check_readable(t)?;
        if let Some(packed) = &t.packed {
            let values = t.shape.iter().product::<usize>();
            let cols = t.shape.last().map_or(1, |&n| n.max(1));
            let (rows, step) = (values / cols, (crate::READ / 4 / cols).max(1));
            for from in (0..rows).step_by(step) {
                let to = rows.min(from + step);
                f(crate::Piece::F32(&quantized::rows(
                    self,
                    t,
                    packed,
                    from..to,
                )?));
            }
            return Ok(());
        }
        let io = |e: std::io::Error| format!("`{}`: {}", t.name, crate::io_message(&e));
        let (file, data_at) = &mut self.files[t.file];
        file.seek(SeekFrom::Start(*data_at + t.start)).map_err(io)?;
        let mut left = (t.end - t.start) as usize;
        while left > 0 {
            let k = left.min(crate::READ);
            left -= k;
            if t.dtype == "F32" {
                let x = read_values(file, k, &mut self.values).map_err(io)?;
                f(crate::Piece::F32(x));
                continue;
            }
            let bits = read_values(file, k, &mut self.bits).map_err(io)?;
            if t.dtype == "BF16" {
                f(crate::Piece::Bf16(bits));
                continue;
            }
            self.values.clear();
            self.values.extend(bits.iter().map(|&h| f16_to_f32(h)));
            f(crate::Piece::F32(&self.values));
        }
        // Little memory is quick to get again. A run that resumes reads two
        // such files and must hold less than its params.
        if 4 * self.values.len() + 2 * self.bits.len() < 1 << 20 {
            (self.values, self.bits) = (Vec::new(), Vec::new());
        }
        Ok(())
    }

    /// Whether `a` and `b`, tensors of these files, have the same dtype,
    /// shape and bytes.
    pub fn same_bytes(&mut self, a: &TensorInfo, b: &TensorInfo) -> Result<bool, String> {
        if (&a.dtype, &a.shape, a.end - a.start) != (&b.dtype, &b.shape, b.end - b.start) {
            return Ok(false);
        }
        let own = |t: &TensorInfo| match t.packed.as_deref() {
            None => true,
            Some(Packed::Blocks(_)) => a.packed == b.packed,
            Some(_) => false,
        };
        if !own(a) || !own(b) {
            return Ok(false);
        }
        if !self.later.is_empty() {
            return Err(format!(
                "`{}` may be a copy of `{}`, which only all files of the model tell. Get them \
                 with `frugl download`",
                a.name, b.name
            ));
        }
        let io = |e: std::io::Error| format!("`{}`: {}", a.name, crate::io_message(&e));
        let (mut x, mut y) = (Vec::new(), Vec::new());
        // Tensors that differ mostly differ early, so the pieces start
        // small and grow.
        let (mut at, mut step) = (0, 1 << 16);
        while at < a.end - a.start {
            let k = (a.end - a.start - at).min(step as u64) as usize;
            step = (2 * step).min(crate::READ);
            x.resize(k, 0);
            y.resize(k, 0);
            for (t, buf) in [(a, &mut x), (b, &mut y)] {
                let (file, data_at) = &mut self.files[t.file];
                file.seek(SeekFrom::Start(*data_at + t.start + at))
                    .map_err(io)?;
                file.read_exact(&mut buf[..k]).map_err(io)?;
            }
            if x[..k] != y[..k] {
                return Ok(false);
            }
            at += k as u64;
        }
        Ok(true)
    }

    /// Passes the bytes of `t` to `f`, in pieces of whole values of up to 8
    /// bytes.
    pub(crate) fn read_bytes(
        &mut self,
        t: &TensorInfo,
        mut f: impl FnMut(&[u8]),
    ) -> Result<(), String> {
        let io = |e: std::io::Error| format!("`{}`: {}", t.name, crate::io_message(&e));
        let n = (t.end - t.start) as usize;
        let (file, data_at) = &mut self.files[t.file];
        file.seek(SeekFrom::Start(*data_at + t.start)).map_err(io)?;
        let mut buf = vec![0; n.min(crate::READ)];
        let mut left = n;
        while left > 0 {
            let k = left.min(buf.len());
            file.read_exact(&mut buf[..k]).map_err(io)?;
            f(&buf[..k]);
            left -= k;
        }
        Ok(())
    }

    /// The bytes `range` of `t`.
    pub(crate) fn part(
        &mut self,
        t: &TensorInfo,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<u8>, String> {
        let part = TensorInfo {
            start: t.start + range.start as u64,
            end: t.start + range.end as u64,
            ..t.clone()
        };
        let mut out = Vec::with_capacity(range.len());
        self.read_bytes(&part, |b| out.extend(b))?;
        Ok(out)
    }

    /// The values `range` of `t`, a tensor of these files, as
    /// [`SafeTensors::read`] gives them.
    pub(crate) fn read_range(
        &mut self,
        t: &TensorInfo,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<f32>, String> {
        if let Some(packed) = &t.packed {
            let cols = t.shape.last().map_or(1, |&n| n.max(1));
            let first = range.start / cols;
            let mut rows = quantized::rows(self, t, packed, first..range.end.div_ceil(cols))?;
            rows.truncate(range.end - first * cols);
            rows.drain(..range.start - first * cols);
            return Ok(rows);
        }
        let elems: usize = t.shape.iter().product();
        let bytes = (t.end - t.start) / elems.max(1) as u64;
        self.read(&TensorInfo {
            shape: vec![range.len()],
            start: t.start + range.start as u64 * bytes,
            end: t.start + range.end as u64 * bytes,
            ..t.clone()
        })
    }

    /// The values of `t`, a tensor of these files, as f32. f16 and bf16
    /// values convert exactly.
    pub fn read(&mut self, t: &TensorInfo) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(t.shape.iter().product());
        self.read_pieces(t, |p| p.extend_f32(&mut out))?;
        Ok(out)
    }
}

/// Numbers that any bytes are a value of, so that a file may be read to them.
trait AnyBytes: Copy + Default {}
impl AnyBytes for f32 {}
impl AnyBytes for u16 {}

/// Reads `n` bytes of `file`, little-endian values, to the start of `out` and
/// gives them. `out` grows if it is shorter. The file is read to where the
/// values are used, with no copy.
fn read_values<'a, T: AnyBytes>(
    file: &mut impl Read,
    n: usize,
    out: &'a mut Vec<T>,
) -> std::io::Result<&'a [T]> {
    let len = n / size_of::<T>();
    if out.len() < len {
        out.resize(len, T::default());
    }
    let out = &mut out[..len];
    // SAFETY: these are the bytes of `out`, which nothing else uses while
    // `bytes` lives. A byte needs no alignment and `T` takes any bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), size_of_val(out)) };
    file.read_exact(bytes)?;
    if cfg!(target_endian = "big") {
        bytes
            .chunks_exact_mut(size_of::<T>())
            .for_each(<[u8]>::reverse);
    }
    Ok(out)
}

/// Fails unless frugl reads the values of `t`: F32, F16 or BF16.
pub fn check_readable(t: &TensorInfo) -> Result<(), String> {
    match t.dtype.as_str() {
        "F32" | "F16" | "BF16" => Ok(()),
        d => Err(format!(
            "`{}` is {d}, frugl reads F32, F16 and BF16 tensors",
            t.name
        )),
    }
}

/// The metadata and tensors of a header, for `data` bytes of tensor data.
fn parse_header(head: &[u8], data: u64) -> Result<(Metadata, Vec<TensorInfo>), String> {
    let bad = |e: String| format!("bad safetensors header: {e}");
    let Json::Obj(members) = Json::parse(head).map_err(bad)? else {
        return Err(bad("not a JSON object".into()));
    };
    let mut metadata = Vec::new();
    let mut tensors = Vec::new();
    for (name, v) in members {
        if name == METADATA {
            let Json::Obj(meta) = v else {
                return Err(bad(format!("`{METADATA}` is not an object")));
            };
            for (k, v) in meta {
                match v {
                    Json::Str(s) => metadata.push((k, s)),
                    _ => return Err(bad(format!("metadata `{k}` is not a string"))),
                }
            }
            continue;
        }
        let t = tensor_info(&name, &v).map_err(|e| bad(format!("tensor `{name}`: {e}")))?;
        tensors.push(t);
    }
    let mut order: Vec<&TensorInfo> = tensors.iter().collect();
    order.sort_by_key(|t| (t.start, t.end));
    let mut at = 0;
    for t in order {
        if t.start != at {
            let what = if t.start < at {
                "overlap"
            } else {
                "leave a gap"
            };
            return Err(bad(format!(
                "the data of `{}` starts at byte {}, so tensors {what}",
                t.name, t.start
            )));
        }
        at = t.end;
    }
    if at > data {
        return Err(format!(
            "the file looks cut short: its tensors take {at} bytes, but it has \
             {data} bytes of data. Download it again"
        ));
    }
    if at < data {
        return Err(bad(format!(
            "the tensors take {at} bytes, but the file has {data} bytes of data"
        )));
    }
    Ok((metadata, tensors))
}

fn tensor_info(name: &str, v: &Json) -> Result<TensorInfo, String> {
    let Json::Obj(fields) = v else {
        return Err("not an object".into());
    };
    let field = |f: &str| {
        let v = fields.iter().find(|m| m.0 == f).map(|m| &m.1);
        v.ok_or_else(|| format!("no `{f}`"))
    };
    if let Some((k, _)) = fields
        .iter()
        .find(|m| !["dtype", "shape", "data_offsets"].contains(&m.0.as_str()))
    {
        return Err(format!("unknown field `{k}`"));
    }
    let Json::Str(dtype) = field("dtype")? else {
        return Err("`dtype` is not a string".into());
    };
    let size = dtype_bytes(dtype).ok_or_else(|| format!("unknown dtype {dtype:?}"))?;
    let ints = |f: &str| -> Result<Vec<u64>, String> {
        let Json::Arr(items) = field(f)? else {
            return Err(format!("`{f}` is not an array"));
        };
        items
            .iter()
            .map(|i| i.as_u64())
            .collect::<Option<_>>()
            .ok_or_else(|| format!("`{f}` holds something other than whole numbers"))
    };
    let shape = ints("shape")?;
    let [start, end] = ints("data_offsets")?[..] else {
        return Err("`data_offsets` does not hold two numbers".into());
    };
    let bytes = shape
        .iter()
        .try_fold(size, |n, &d| n.checked_mul(d))
        .ok_or("the shape is too large")?;
    if start > end || end - start != bytes {
        return Err(format!(
            "{dtype}{shape:?} takes {bytes} bytes, but `data_offsets` is [{start}, {end}]"
        ));
    }
    Ok(TensorInfo {
        name: name.to_string(),
        dtype: dtype.clone(),
        shape: shape.iter().map(|&d| d as usize).collect(),
        file: 0,
        start,
        end,
        packed: None,
    })
}

/// The f32 of the bfloat16 value with bits `b`.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// A tensor to write: its name, its shape and a function that gives its
/// row-major values when they are written.
pub struct Out<'a> {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Values<'a>,
}

/// Gives the values of a tensor to write, maybe made on demand or read from
/// a file.
pub type Values<'a> = Box<dyn Fn() -> std::io::Result<Cow<'a, [f32]>> + 'a>;

/// Writes the start of a safetensors file with `metadata` to `w`: all of it
/// but the values of `tensors`, given by name and shape, which must follow
/// in that order as `dtype`, which is f32 or bf16.
pub(crate) fn write_head<'a>(
    w: &mut impl Write,
    metadata: &[(&str, &str)],
    dtype: DType,
    tensors: impl Iterator<Item = (&'a str, &'a [usize])>,
) -> std::io::Result<()> {
    let of = match dtype {
        DType::BF16 => "BF16",
        _ => "F32",
    };
    let metadata: Vec<_> = (metadata.iter())
        .map(|&(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let tensors: Vec<_> = tensors
        .map(|(name, shape)| (name.to_string(), of.to_string(), shape.to_vec()))
        .collect();
    write_header(w, &metadata, tensors.iter())
}

/// Writes the start of a safetensors file with `metadata` to `w`: all of it but
/// the bytes of `tensors`, given by name, dtype and shape, which must follow in
/// that order.
pub(crate) fn write_header<'a>(
    w: &mut impl Write,
    metadata: &[(String, String)],
    tensors: impl Iterator<Item = &'a (String, String, Vec<usize>)>,
) -> std::io::Result<()> {
    let mut head = String::from("{");
    if !metadata.is_empty() {
        head += &format!("{}:{{", quote(METADATA));
        let kv: Vec<String> = metadata
            .iter()
            .map(|(k, v)| format!("{}:{}", quote(k), quote(v)))
            .collect();
        head += &kv.join(",");
        head += "},";
    }
    let mut at = 0;
    for (name, of, shape) in tensors {
        let size = dtype_bytes(of).expect("a dtype that this file knows") as usize;
        let end = at + size * shape.iter().product::<usize>();
        let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
        head += &format!(
            "{}:{{\"dtype\":\"{of}\",\"shape\":[{}],\"data_offsets\":[{at},{end}]}},",
            quote(name),
            shape.join(",")
        );
        at = end;
    }
    if head.ends_with(',') {
        head.pop();
    }
    head.push('}');
    // The data starts 8-aligned, as the safetensors library writes it.
    while head.len() % 8 != 0 {
        head.push(' ');
    }
    w.write_all(&(head.len() as u64).to_le_bytes())?;
    w.write_all(head.as_bytes())
}

/// Writes `tensors` as f32 with `metadata` to `w`, in a safetensors file.
pub fn write(
    w: &mut impl Write,
    metadata: &[(&str, &str)],
    tensors: &[Out],
) -> std::io::Result<()> {
    write_as(w, metadata, DType::F32, tensors)
}

/// As [`write`], with the values as `dtype`, which is f32 or bf16. To bf16
/// they are rounded to nearest even.
pub(crate) fn write_as(
    w: &mut impl Write,
    metadata: &[(&str, &str)],
    dtype: DType,
    tensors: &[Out],
) -> std::io::Result<()> {
    let heads = tensors.iter().map(|t| (&t.name[..], &t.shape[..]));
    write_head(w, metadata, dtype, heads)?;
    let mut buf = Vec::with_capacity(1 << 16);
    for t in tensors {
        let data = (t.data)()?;
        assert_eq!(
            data.len(),
            t.shape.iter().product::<usize>(),
            "the values of `{}` do not fill its shape",
            t.name
        );
        for chunk in data.chunks(1 << 14) {
            buf.clear();
            match dtype {
                DType::BF16 => buf.extend(chunk.iter().flat_map(|&v| to_bf16(v).to_le_bytes())),
                _ => buf.extend(chunk.iter().flat_map(|v| v.to_le_bytes())),
            }
            w.write_all(&buf)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn file(head: &str, data: &[u8]) -> Vec<u8> {
        let mut f = (head.len() as u64).to_le_bytes().to_vec();
        f.extend(head.as_bytes());
        f.extend(data);
        f
    }

    fn open(bytes: Vec<u8>) -> Result<SafeTensors<Cursor<Vec<u8>>>, String> {
        let len = bytes.len() as u64;
        SafeTensors::new(Cursor::new(bytes), len)
    }

    fn out<'a>(name: &str, shape: &[usize], data: &'a [f32]) -> Out<'a> {
        Out {
            name: name.into(),
            shape: shape.to_vec(),
            data: Box::new(move || Ok(Cow::Borrowed(data))),
        }
    }

    #[test]
    fn written_files_read_back_bit_exact() {
        let a = [1.5f32, -0.0, f32::NAN, f32::MIN_POSITIVE / 2.0, 1e30, -7.25];
        let b = [3.0f32];
        let tensors = [
            out("a.weight", &[2, 3], &a),
            out("b", &[], &b),
            out("empty", &[0, 4], &[]),
        ];
        let mut bytes = Vec::new();
        write(
            &mut bytes,
            &[("format", "pt"), ("note", "\"hi\"")],
            &tensors,
        )
        .unwrap();
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        assert_eq!((8 + n) % 8, 0);
        let mut st = open(bytes).unwrap();
        assert_eq!(
            st.metadata,
            [
                ("format".into(), "pt".into()),
                ("note".into(), "\"hi\"".into())
            ]
        );
        assert_eq!(st.meta("format"), Some("pt"));
        let names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a.weight", "b", "empty"]);
        for (t, want) in st.tensors.clone().iter().zip([&a[..], &b[..], &[][..]]) {
            let got = st.read(t).unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(want), "{}", t.name);
        }
        assert_eq!(st.get("b").unwrap().shape, Vec::<usize>::new());
    }

    /// Long tensors that differ only in their last value are not the same.
    #[test]
    fn same_bytes_reads_all_of_long_tensors() {
        let a = vec![0.5f32; 40_000];
        let mut b = a.clone();
        b[39_999] = 1.0;
        let tensors = [("a", &a), ("b", &b), ("c", &a)].map(|(n, v)| out(n, &[40_000], v));
        let mut bytes = Vec::new();
        write(&mut bytes, &[], &tensors).unwrap();
        let mut st = open(bytes).unwrap();
        let t = st.tensors.clone();
        assert_eq!(st.same_bytes(&t[0], &t[1]), Ok(false));
        assert_eq!(st.same_bytes(&t[0], &t[2]), Ok(true));
    }

    #[test]
    fn half_precision_converts_exactly() {
        let h = |bits: u16| f16_to_f32(bits);
        assert_eq!(h(0x3c00), 1.0);
        assert_eq!(h(0xc000), -2.0);
        assert_eq!(h(0x7bff), 65504.0);
        assert_eq!(h(0x0400), 2f32.powi(-14));
        assert_eq!(h(0x0001), 2f32.powi(-24));
        assert_eq!(h(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(h(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(h(0x7c00), f32::INFINITY);
        assert_eq!(h(0xfc00), f32::NEG_INFINITY);
        assert!(h(0x7e00).is_nan());
        assert_eq!(h(0x3555), 0.333_251_95);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc0a0), -5.0);

        let f16: Vec<u8> = [0x3c00u16, 0x0001, 0xfc00]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16: Vec<u8> = [0x3f80u16, 0xc0a0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut data = f16.clone();
        data.extend(&bf16);
        let head = r#"{"h":{"dtype":"F16","shape":[3],"data_offsets":[0,6]},
                       "b":{"dtype":"BF16","shape":[1,2],"data_offsets":[6,10]}}"#;
        let mut st = open(file(head, &data)).unwrap();
        let [h_, b_] = [st.tensors[0].clone(), st.tensors[1].clone()];
        assert_eq!(
            st.read(&h_).unwrap(),
            [1.0, 2f32.powi(-24), f32::NEG_INFINITY]
        );
        assert_eq!(st.read(&b_).unwrap(), [1.0, -5.0]);
    }

    /// The bits of the values of tensors of these dtypes and lengths, read
    /// one after the other, must be those that the bytes of the file stand
    /// for.
    fn reads_bits(tensors: &[(&str, usize)]) {
        let (mut head, mut data) = (Vec::new(), Vec::new());
        for (i, &(dtype, n)) in tensors.iter().enumerate() {
            let from = data.len();
            let len = n * dtype_bytes(dtype).unwrap() as usize;
            data.extend((from..from + len).map(|i| (i * 7 + i / 251) as u8));
            head.push(format!(
                r#""{i}":{{"dtype":"{dtype}","shape":[{n}],"data_offsets":[{from},{}]}}"#,
                data.len()
            ));
        }
        let mut st = open(file(&format!("{{{}}}", head.join(",")), &data)).unwrap();
        for t in st.tensors.clone() {
            let bytes = &data[t.start as usize..t.end as usize];
            let halves = bytes.as_chunks().0.iter().map(|&b| u16::from_le_bytes(b));
            let want: Vec<u32> = match &t.dtype[..] {
                "F32" => {
                    let words = bytes.as_chunks().0.iter();
                    words.map(|&b| u32::from_le_bytes(b)).collect()
                }
                "BF16" => halves.map(u32::from).collect(),
                _ => halves.map(|h| f16_to_f32(h).to_bits()).collect(),
            };
            let mut got = Vec::new();
            st.read_pieces(&t, |p| match p {
                crate::Piece::F32(x) => got.extend(x.iter().map(|x| x.to_bits())),
                crate::Piece::Bf16(b) => got.extend(b.iter().map(|&b| u32::from(b))),
            })
            .unwrap();
            assert!(got == want, "{t:?}");
        }
    }

    /// The memory that values are read to keeps nothing of the tensor before.
    #[test]
    fn tensors_of_any_length_read_one_after_the_other() {
        let lengths = [0, 5, 1, 0, 3, 8, 2];
        let of = |n| ["F32", "BF16", "F16", "F32"].map(|d| (d, n));
        reads_bits(&lengths.map(of).concat());
    }

    #[test]
    fn a_tensor_longer_than_a_piece_reads_in_order() {
        let n = crate::READ / 2;
        reads_bits(&[("BF16", n + 1), ("F32", n / 2 + 1), ("F16", n + 3)]);
    }

    #[test]
    fn malformed_files_are_rejected() {
        let t = |name: &str, dtype: &str, shape: &str, a: u64, b: u64| {
            format!(r#""{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[{a},{b}]}}"#)
        };
        let ok = t("x", "F32", "[2]", 0, 8);
        let cases: Vec<(Vec<u8>, &str)> = vec![
            (b"abc".to_vec(), "shorter than 8 bytes"),
            (
                [&u64::MAX.to_le_bytes()[..], b"{}"].concat(),
                "a safetensors header of 18446744073709551615 bytes, the most is 100000000. \
                 Is this a safetensors file?",
            ),
            (
                [&100u64.to_le_bytes()[..], b"{}"].concat(),
                "a safetensors header of 100 bytes, but the file has 10 bytes",
            ),
            (file("[]", &[]), "bad safetensors header: not a JSON object"),
            (file("{", &[]), "bad JSON at byte 1: expected a string"),
            (
                file(&format!("{{{ok},{ok}}}"), &[0; 8]),
                "the name \"x\" is given twice",
            ),
            (
                file(&format!("{{{}}}", t("x", "F32", "[3]", 0, 8)), &[0; 8]),
                "tensor `x`: F32[3] takes 12 bytes, but `data_offsets` is [0, 8]",
            ),
            (
                file(&format!("{{{}}}", t("x", "Q4", "[2]", 0, 8)), &[0; 8]),
                "tensor `x`: unknown dtype \"Q4\"",
            ),
            (
                file(&format!("{{{}}}", t("x", "F32", "[-2]", 0, 8)), &[0; 8]),
                "tensor `x`: `shape` holds something other than whole numbers",
            ),
            (
                file(
                    &format!("{{{}}}", t("x", "F32", "[4294967296,4294967296,4]", 0, 8)),
                    &[0; 8],
                ),
                "tensor `x`: the shape is too large",
            ),
            (
                file(r#"{"x":{"dtype":"F32","shape":[2]}}"#, &[0; 8]),
                "tensor `x`: no `data_offsets`",
            ),
            (
                file(
                    r#"{"x":{"dtype":"F32","shape":[0],"data_offsets":[0,0],"y":1}}"#,
                    &[],
                ),
                "tensor `x`: unknown field `y`",
            ),
            (
                file(&format!("{{{ok},{}}}", t("y", "F32", "[1]", 4, 8)), &[0; 8]),
                "the data of `y` starts at byte 4, so tensors overlap",
            ),
            (
                file(&format!("{{{}}}", t("y", "F32", "[1]", 4, 8)), &[0; 8]),
                "the data of `y` starts at byte 4, so tensors leave a gap",
            ),
            (
                file(&format!("{{{ok}}}"), &[0; 12]),
                "the tensors take 8 bytes, but the file has 12 bytes of data",
            ),
            (
                file(&format!("{{{ok}}}"), &[0; 4]),
                "the file looks cut short: its tensors take 8 bytes, but it has 4 bytes \
                 of data. Download it again",
            ),
            (
                file(r#"{"__metadata__":{"a":1}}"#, &[]),
                "metadata `a` is not a string",
            ),
        ];
        for (bytes, want) in cases {
            let e = open(bytes).err().unwrap();
            assert!(e.ends_with(want), "want `{want}`, got `{e}`");
        }

        let head = format!("{{{}}}", t("x", "I64", "[1]", 0, 8));
        let mut st = open(file(&head, &[0; 8])).unwrap();
        let x = st.tensors[0].clone();
        assert_eq!(
            st.read(&x).unwrap_err(),
            "`x` is I64, frugl reads F32, F16 and BF16 tensors"
        );
    }

    #[test]
    fn detects_safetensors_files() {
        assert!(is_safetensors(&file("{}", &[])));
        assert!(!is_safetensors(b"frugl checkpoint 1\n"));
        assert!(!is_safetensors(&file("[]", &[])));
        assert!(!is_safetensors(&[0; 8]));
    }

    /// An index names each of its files once, in the order of the index.
    #[test]
    fn index_files_are_named_once_in_order() {
        let index = br#"{"metadata": {"total_size": 16},
            "weight_map": {"b": "model-00002-of-00002.safetensors",
                           "a": "model-00001-of-00002.safetensors",
                           "c": "model-00002-of-00002.safetensors"}}"#;
        assert_eq!(
            index_files(index).unwrap(),
            [
                "model-00002-of-00002.safetensors",
                "model-00001-of-00002.safetensors"
            ]
        );
        assert_eq!(
            index_files(b"{}").unwrap_err(),
            "bad safetensors index: no `weight_map` object"
        );
    }

    /// frugl reads the files that an index names and `frugl new --job`
    /// copies them, so a name must not lead out of the directory.
    #[test]
    fn an_index_names_only_files_next_to_it() {
        for f in ["../w", "/tmp/w", "a/w", "a\\\\w", "c:w", "."] {
            let f = format!("{f}.safetensors");
            let index = format!(r#"{{"weight_map": {{"a": "{f}"}}}}"#);
            let e = index_files(index.as_bytes()).unwrap_err();
            assert!(
                e.ends_with("is not a .safetensors or .gguf file next to it"),
                "{e}"
            );
        }
        for f in ["", "config.json", "reward.py"] {
            let index = format!(r#"{{"weight_map": {{"a": "{f}"}}}}"#);
            assert!(index_files(index.as_bytes()).is_err(), "{f}");
        }
    }

    #[test]
    fn a_file_that_is_not_there_says_how_to_get_it() {
        let temp = std::env::temp_dir().join(format!("frugl-gone-{}", std::process::id()));
        for (folder, says) in [
            ("hf/o/m", "run: frugl download o/m"),
            ("mine", "put it next to it"),
        ] {
            let dir = temp.join(folder);
            std::fs::create_dir_all(&dir).unwrap();
            let index = dir.join("index.json");
            std::fs::write(&index, r#"{"weight_map": {"w": "1.safetensors"}}"#).unwrap();
            let e = SafeTensors::open_index(&index).err().unwrap();
            assert!(e.starts_with("1.safetensors: No such file"), "{e}");
            assert!(e.ends_with(says), "{e}");
        }
        std::fs::remove_dir_all(&temp).unwrap();
    }

    /// Searching a list for each tensor of an index took minutes with this
    /// many.
    #[test]
    fn a_long_index_opens_in_seconds() {
        const N: usize = 200_000;
        let dir = std::env::temp_dir().join(format!("frugl_long_index_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tensor = |i| {
            format!(
                r#""t{i}":{{"dtype":"U8","shape":[1],"data_offsets":[{i},{}]}}"#,
                i + 1
            )
        };
        let head = (0..N).map(tensor).collect::<Vec<_>>().join(",");
        std::fs::write(
            dir.join("w.safetensors"),
            file(&format!("{{{head}}}"), &[0; N]),
        )
        .unwrap();
        let map = |f: &dyn Fn(usize) -> String| {
            let map = (0..N).map(|i| format!(r#""t{i}":"{}""#, f(i)));
            format!(
                r#"{{"weight_map":{{{}}}}}"#,
                map.collect::<Vec<_>>().join(",")
            )
        };
        std::fs::write(dir.join("i"), map(&|_| "w.safetensors".into())).unwrap();
        let start = std::time::Instant::now();
        let st = SafeTensors::open_index(&dir.join("i")).map(|st| st.tensors.len());
        let files = index_files(map(&|i| format!("w{i}.safetensors")).as_bytes()).map(|f| f.len());
        let took = start.elapsed();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((st, files), (Ok(N), Ok(N)));
        assert!(took.as_secs() < 20, "{took:?}");
    }
}
