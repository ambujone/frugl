//! Reads the file that `torch.export.save` writes: a zip archive without
//! compression that holds the graph as JSON and each tensor as raw bytes.
//! Its pickles are never read.

use crate::json::Json;
use crate::safetensors::{bf16_to_f32, f16_to_f32};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// How to write a file that frugl reads.
pub const SAVE: &str = "save the model with `torch.export.save(torch.export.export(model.eval(), \
                        (tokens,)), \"model.pt2\")` in PyTorch 2.9 or newer";

/// The dtypes that a PyTorch 2 archive gives by number, their bytes and
/// what they are to frugl.
pub fn dtype(number: u64) -> Option<(&'static str, usize)> {
    Some(match number {
        1 => ("u8", 1),
        2 => ("i8", 1),
        3 => ("i16", 2),
        4 => ("i32", 4),
        5 => ("i64", 8),
        6 => ("f16", 2),
        7 => ("f32", 4),
        8 => ("f64", 8),
        12 => ("bool", 1),
        13 => ("bf16", 2),
        _ => return None,
    })
}

pub struct Archive {
    file: File,
    /// Each file in the archive: where its bytes start and how many.
    files: HashMap<String, (u64, u64)>,
    /// The folder that holds all of them.
    root: String,
    /// The tensors by their names in the model.
    tensors: HashMap<String, Tensor>,
}

/// A tensor of the archive.
#[derive(Clone, PartialEq)]
pub struct Tensor {
    pub path: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
    /// Whether PyTorch gives it a gradient.
    pub trains: bool,
}

impl Tensor {
    /// Whether both have a value at the same place.
    pub fn shares(&self, other: &Tensor) -> bool {
        let last = |t: &Tensor| {
            let far = t
                .shape
                .iter()
                .zip(&t.strides)
                .map(|(d, s)| s.saturating_mul(d - 1));
            far.fold(t.offset, usize::saturating_add)
        };
        self.path == other.path && self.offset <= last(other) && other.offset <= last(self)
    }
}

fn le(b: &[u8], at: usize, n: usize) -> Option<u64> {
    let b = b.get(at..at + n)?;
    Some(b.iter().rev().fold(0, |v, &x| v << 8 | x as u64))
}

/// The whole number that the schema writes as `{"as_int": n}`.
pub fn int(j: &Json) -> Option<usize> {
    j.get("as_int")?.as_u64()?.try_into().ok()
}

fn ints(j: Option<&Json>) -> Option<Vec<usize>> {
    match j? {
        Json::Arr(items) => items.iter().map(int).collect(),
        _ => None,
    }
}

/// The dtype and the shape of a tensor's `meta`. An error names what frugl
/// cannot take.
pub fn meta(j: &Json) -> Result<(&'static str, Vec<usize>), String> {
    let number = j.get("dtype").and_then(Json::as_u64).unwrap_or(0);
    let (name, _) = dtype(number).ok_or("it has a dtype that frugl does not know")?;
    let shape = ints(j.get("sizes"))
        .ok_or("its shape is not fixed: export the model without `dynamic_shapes`")?;
    let n = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    if n.is_none_or(|n| n == 0 || n > isize::MAX as usize / 8) {
        return Err(format!("frugl has no tensor of shape {shape:?}"));
    }
    Ok((name, shape))
}

impl Archive {
    pub fn open(path: &Path) -> Result<Archive, String> {
        let io = |e: std::io::Error| crate::io_message(&e);
        let mut file = File::open(path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();
        // The directory of a zip file is at its end.
        let tail_len = len.min(1 << 17);
        let mut tail = vec![0; tail_len as usize];
        file.seek(SeekFrom::Start(len - tail_len)).map_err(io)?;
        file.read_exact(&mut tail).map_err(io)?;
        let bad = || format!("this is not a file of torch.export: {SAVE}");
        let end = tail.windows(4).rposition(|w| w == b"PK\x05\x06");
        let end = end.ok_or_else(bad)?;
        let mut size = le(&tail, end + 12, 4).ok_or_else(bad)?;
        let mut start = le(&tail, end + 16, 4).ok_or_else(bad)?;
        // Large archives keep the place of the directory in a second record.
        // The 20 bytes before the end say where that is.
        let second = end
            .checked_sub(20)
            .filter(|&s| tail[s..].starts_with(b"PK\x06\x07"));
        if let Some(s) = second {
            let place = le(&tail, s + 8, 8).ok_or_else(bad)?;
            let at = place.checked_sub(len - tail_len).ok_or_else(bad)? as usize;
            size = at
                .checked_add(40)
                .and_then(|a| le(&tail, a, 8))
                .ok_or_else(bad)?;
            start = le(&tail, at + 48, 8).ok_or_else(bad)?;
        }
        if start.checked_add(size).is_none_or(|e| e > len) {
            return Err(bad());
        }
        let mut dir = vec![0; size as usize];
        file.seek(SeekFrom::Start(start)).map_err(io)?;
        file.read_exact(&mut dir).map_err(io)?;
        let mut files = HashMap::new();
        let mut at = 0;
        while dir.get(at..at + 4) == Some(b"PK\x01\x02") {
            let field = |k, n| le(&dir, at + k, n).ok_or_else(bad);
            let (method, mut size, mut place) = (field(10, 2)?, field(24, 4)?, field(42, 4)?);
            let (name, extra) = (field(28, 2)? as usize, field(30, 2)? as usize);
            let text = dir.get(at + 46..at + 46 + name).ok_or_else(bad)?;
            let text = String::from_utf8_lossy(text).into_owned();
            // Sizes of 4 GiB and more are in an extra field.
            let (mut x, stop) = (at + 46 + name, at + 46 + name + extra);
            while x + 4 <= stop {
                let (id, n) = (le(&dir, x, 2), le(&dir, x + 2, 2).ok_or_else(bad)? as usize);
                if id == Some(1) {
                    let mut y = x + 4;
                    // The packed size comes between the two.
                    for (v, keep) in [(size, 0), (field(20, 4)?, 1), (place, 2)] {
                        if v == u32::MAX as u64 {
                            let long = le(&dir, y, 8).ok_or_else(bad)?;
                            match keep {
                                0 => size = long,
                                2 => place = long,
                                _ => {}
                            }
                            y += 8;
                        }
                    }
                }
                x += 4 + n;
            }
            if method != 0 {
                return Err(format!("`{text}` is compressed: {SAVE}"));
            }
            files.insert(text, (place, size));
            at = stop + field(32, 2)? as usize;
        }
        let graph = "/models/model.json";
        let root = files.keys().find_map(|f| f.strip_suffix(graph));
        let root = root.ok_or_else(bad)?.to_string();
        let mut a = Archive {
            file,
            files,
            root,
            tensors: HashMap::new(),
        };
        if a.bytes("byteorder").is_ok_and(|b| b.starts_with(b"big")) {
            return Err(
                "it is from a big-endian machine. Export the model on a little-endian one".into(),
            );
        }
        for (folder, config) in [
            ("weights", "model_weights_config.json"),
            ("constants", "model_constants_config.json"),
        ] {
            let folder = format!("data/{folder}");
            let j = Json::parse(&a.bytes(&format!("{folder}/{config}"))?)?;
            let Some(Json::Obj(all)) = j.get("config") else {
                return Err(bad());
            };
            for (name, t) in all {
                let m = t.get("tensor_meta");
                // Only what is asked for has to be readable.
                let (Some(m), Some(file)) = (m, t.get("path_name").and_then(Json::as_str)) else {
                    continue;
                };
                if t.get("use_pickle") == Some(&Json::Bool(true)) {
                    continue;
                }
                let (Ok((dtype, shape)), Some(strides), Some(offset)) = (
                    meta(m),
                    ints(m.get("strides")),
                    m.get("storage_offset").and_then(int),
                ) else {
                    continue;
                };
                let t = Tensor {
                    path: format!("{folder}/{file}"),
                    dtype,
                    shape,
                    strides,
                    offset,
                    trains: m.get("requires_grad") != Some(&Json::Bool(false)),
                };
                a.tensors.insert(name.clone(), t);
            }
        }
        Ok(a)
    }

    /// The JSON text of the graph.
    pub fn graph(&self) -> Result<Json, String> {
        Json::parse(&self.bytes("models/model.json")?)
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        (self.tensors.get(name)).ok_or_else(|| format!("it has no values for `{name}`: {SAVE}"))
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let io = |e: std::io::Error| crate::io_message(&e);
        let name = format!("{}/{name}", self.root);
        let gone = || format!("it has no `{name}`: {SAVE}");
        let &(place, size) = self.files.get(&name).ok_or_else(gone)?;
        let mut file = &self.file;
        let len = file.metadata().map_err(io)?.len();
        file.seek(SeekFrom::Start(place)).map_err(io)?;
        let mut head = [0; 30];
        file.read_exact(&mut head).map_err(io)?;
        let skip = le(&head, 26, 2).unwrap() + le(&head, 28, 2).unwrap();
        if !head.starts_with(b"PK\x03\x04") || size > len {
            return Err(gone());
        }
        file.seek(SeekFrom::Current(skip as i64)).map_err(io)?;
        let mut out = vec![0; size as usize];
        file.read_exact(&mut out).map_err(io)?;
        Ok(out)
    }

    /// Whether the archive holds every value of `t`. Gives the bytes of one.
    pub fn check(&self, t: &Tensor) -> Result<usize, String> {
        let size = (1..14)
            .filter_map(dtype)
            .find(|d| d.0 == t.dtype)
            .unwrap()
            .1;
        let last = (t.shape.iter().zip(&t.strides)).try_fold(t.offset, |at, (d, s)| {
            s.checked_mul(d - 1).and_then(|n| at.checked_add(n))
        });
        let held = self.files.get(&format!("{}/{}", self.root, t.path));
        let held = held.map_or(0, |f| f.1 as usize / size);
        // Strides of 0 make many values of a few.
        let many = t.shape.iter().product::<usize>() > held.max(1 << 24);
        if t.strides.len() != t.shape.len() || last.is_none_or(|l| l >= held) || many {
            return Err(format!("`{}` is too short for its shape: {SAVE}", t.path));
        }
        Ok(size)
    }

    /// The row-major values of `t`, each through `to`.
    pub fn read<T>(&self, t: &Tensor, to: impl Fn(f64) -> T) -> Result<Vec<T>, String> {
        let size = self.check(t)?;
        let bytes = self.bytes(&t.path)?;
        let mut out = Vec::with_capacity(t.shape.iter().product());
        let mut at = vec![0; t.shape.len()];
        let mut from = t.offset;
        loop {
            let b = &bytes[from * size..][..size];
            let raw = le(b, 0, size).unwrap();
            out.push(to(match t.dtype {
                "f32" => f32::from_bits(raw as u32) as f64,
                "f64" => f64::from_bits(raw),
                "f16" => f16_to_f32(raw as u16) as f64,
                "bf16" => bf16_to_f32(raw as u16) as f64,
                "i8" => raw as u8 as i8 as f64,
                "i16" => raw as u16 as i16 as f64,
                "i32" => raw as u32 as i32 as f64,
                "i64" => raw as i64 as f64,
                _ => raw as f64,
            }));
            // The next index, the last axis first.
            let mut k = at.len();
            loop {
                if k == 0 {
                    return Ok(out);
                }
                k -= 1;
                at[k] += 1;
                from += t.strides[k];
                if at[k] < t.shape[k] {
                    break;
                }
                from -= at[k] * t.strides[k];
                at[k] = 0;
            }
        }
    }
}
