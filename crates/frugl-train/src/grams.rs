//! The n-gram embeddings of a model such as Qwen 4.
//!
//! Such a model file holds a table of many millions of rows. Each token of a
//! text picks some of them, by the hash of the token and the one before it
//! or of these and the one before them. A program that reads them has the
//! input [`INPUT`], for each token its rows one after the other. The table
//! is no param: it stays in the file of `model M from "file"` and the host
//! reads the rows that a batch needs. The file also holds the numbers of
//! the hash. A GGUF file has these in its metadata and the table in one tensor,
//! mostly in blocks.

use crate::hf::InGguf;
use crate::json::Json;
use crate::native::in_parallel;
use crate::quantized::{Packed, fp8_to_f32};
use crate::safetensors::{SafeTensors, bf16_to_f32, f16_to_f32};
use frugl_ir::Graph;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// The input of a graph that reads n-gram embeddings, `f32[B, T, P]`.
pub(crate) const INPUT: &str = "grams";

/// What the names of the table's tensors have in them.
const PART: &str = ".ple_embedding.";

/// The tokens of the longest n-gram.
const LONGEST: usize = 3;

/// Whether `g` reads n-gram embeddings.
pub(crate) fn reads(g: &Graph) -> bool {
    g.inputs.iter().any(|i| i.name == INPUT)
}

/// Whether the tensor `name` is part of a table, which no param reads.
pub(crate) fn in_table(name: &str) -> bool {
    name.contains(PART)
}

/// The rows that one tensor holds.
struct Shard {
    /// The first row.
    first: u64,
    rows: u64,
    /// The file and where the rows start in it.
    file: usize,
    at: u64,
}

/// The table of a model file and the numbers of its hash.
pub(crate) struct Table {
    files: Arc<Vec<File>>,
    /// How many texts asked for their rows ahead. Only the last still asks.
    asked: Arc<AtomicUsize>,
    shards: Vec<Shard>,
    /// The values of a row and the dtype they are stored in.
    dim: usize,
    dtype: String,
    /// How a GGUF file has them.
    kept: Option<InGguf>,
    /// What each value is multiplied with: 1 unless they are in FP8, where
    /// `weight_scale` holds one number for the whole table.
    scale: f32,
    /// What the hash multiplies each token of an n-gram with, the last
    /// token first.
    multipliers: Vec<u64>,
    /// The number of rows and the first row of each of the hashes. The
    /// first half of them are of two tokens and the others of three.
    heads: Vec<(u64, u64)>,
    /// The token that ends a text.
    eos: u32,
}

impl Table {
    /// The table in the safetensors file or index at `path` for a model
    /// that reads `channels` values for each token and whose texts end with
    /// `eos`.
    pub fn open(path: &Path, channels: usize, eos: u32) -> Result<Table, String> {
        let fail = |e: String| format!("{}: {e}", path.display());
        let index = path.extension().is_some_and(|e| e == "json");
        let st = match index {
            true => SafeTensors::open_index(path),
            false => SafeTensors::open(path),
        }
        .map_err(fail)?;
        Table::read(st, channels, eos).map_err(fail)
    }

    fn read(mut st: SafeTensors<File>, channels: usize, eos: u32) -> Result<Table, String> {
        let own = |name: &str| in_table(name) && !name.starts_with("mtp.");
        let mut ints = |last: &str| -> Result<Vec<u64>, String> {
            let ends = format!("{PART}{last}");
            if let Some(list) = st.meta(&ends[1..]) {
                let list = match Json::parse(list.as_bytes()) {
                    Ok(Json::Arr(list)) => list.iter().map(Json::as_u64).collect(),
                    _ => None,
                };
                return list.ok_or_else(|| format!("`{}` is not whole numbers", &ends[1..]));
            }
            let t = (st.tensors.iter()).find(|t| own(&t.name) && t.name.ends_with(&ends));
            let t = t.cloned().ok_or_else(|| {
                format!(
                    "no tensor `{}`, so the file has no table of n-gram embeddings, which \
                     `batch.grams` reads",
                    &ends[1..]
                )
            })?;
            if t.dtype != "I64" {
                return Err(format!("`{}` is {}, expected I64", t.name, t.dtype));
            }
            let mut v = Vec::new();
            st.read_bytes(&t, |b| {
                v.extend(b.as_chunks().0.iter().map(|&x| u64::from_le_bytes(x)));
            })?;
            Ok(v)
        };
        let multipliers = ints("layer_multipliers")?;
        let sizes = ints("ngram_heads_vocab_sizes")?;
        let offsets = ints("ngram_heads_offsets")?;
        let heads: Vec<(u64, u64)> = sizes.into_iter().zip(offsets).collect();
        if multipliers.len() != LONGEST || heads.is_empty() || !heads.len().is_multiple_of(2) {
            return Err(format!(
                "a table of {} hashes of up to {} tokens, frugl reads hashes of two and of three \
                 tokens, as many of each",
                heads.len(),
                multipliers.len()
            ));
        }
        // The shards go by their number and not by the order of the file.
        let mut parts = Vec::new();
        for t in st.tensors.iter().filter(|t| own(&t.name)) {
            let shard = (t.name.split_once("ngram_embedding.shard_"))
                .and_then(|(_, s)| s.strip_suffix(".weight")?.parse::<usize>().ok());
            parts.extend(shard.map(|k| (k, t.clone())));
        }
        parts.sort_by_key(|p| p.0);
        let Some((_, first)) = parts.first() else {
            return Err("the table of n-gram embeddings has no `shard_0.weight`".into());
        };
        let (dim, dtype) = (
            first.shape.last().copied().unwrap_or(0),
            first.dtype.clone(),
        );
        let packed = first.packed.clone();
        let kept = match packed.as_deref() {
            None => None,
            Some(Packed::Gguf(kept)) => Some(kept.clone()),
            Some(_) => return Err(format!("`{}` is in blocks", first.name)),
        };
        if dim * heads.len() != channels {
            return Err(format!(
                "`batch.grams` has {channels} values for each token and the table gives {} x \
                 {dim}: write `grams = {}`",
                heads.len(),
                heads.len() * dim
            ));
        }
        let scale = match dtype.as_str() {
            "BF16" | "F16" | "F32" => 1.0,
            "F8_E4M3" => {
                let ends = format!("{PART}ngram_embedding.weight_scale");
                let t = (st.tensors.iter()).find(|t| own(&t.name) && t.name.ends_with(&ends));
                let t = t
                    .filter(|t| t.shape.iter().product::<usize>() == 1)
                    .cloned();
                let t = t.ok_or_else(|| {
                    format!(
                        "`{}` is in FP8 and the file has no `{}` with one number for the whole \
                         table. Use the original model that it was made from",
                        first.name,
                        &ends[1..]
                    )
                })?;
                st.read_range(&t, 0..1)?[0]
            }
            _ => return Err(format!("`{}` is {dtype}", first.name)),
        };
        let (mut shards, mut rows) = (Vec::new(), 0);
        for (k, (number, t)) in parts.iter().enumerate() {
            if *number != k
                || t.shape.len() != 2
                || t.shape[1] != dim
                || t.dtype != dtype
                || t.packed != packed
            {
                return Err(format!(
                    "`{}` is {} {:?}, expected shard {k} of {dtype} rows of {dim}",
                    t.name, t.dtype, t.shape
                ));
            }
            let (file, at) = st.place(t);
            shards.push(Shard {
                first: rows,
                rows: t.shape[0] as u64,
                file,
                at,
            });
            rows += t.shape[0] as u64;
        }
        let inside = |&(size, at): &(u64, u64)| size > 0 && at.checked_add(size) <= Some(rows);
        if !heads.iter().all(inside) {
            return Err(format!(
                "the table of n-gram embeddings has {rows} rows, fewer than its hashes pick from"
            ));
        }
        Ok(Table {
            files: Arc::new(st.into_files()),
            asked: Arc::default(),
            shards,
            dim,
            dtype,
            kept,
            scale,
            multipliers,
            heads,
            eos,
        })
    }

    /// The values that each token has.
    fn channels(&self) -> usize {
        self.heads.len() * self.dim
    }

    /// The rows of token `p` of `text`. An n-gram that would start before
    /// the text, or in the one before an `eos`, has `eos` in those places.
    fn rows(&self, text: &[u32], p: usize) -> impl Iterator<Item = u64> {
        let eos = u64::from(self.eos);
        let before = |n: usize| p.checked_sub(n).map_or(eos, |q| text[q].into());
        let one = before(1);
        let two = if one == eos { eos } else { before(2) };
        let times = |token: u64, n: usize| token.wrapping_mul(self.multipliers[n]);
        let pair = times(text[p].into(), 0) ^ times(one, 1);
        let mixed = [pair, pair ^ times(two, 2)];
        let half = self.heads.len() / 2;
        (self.heads.iter().enumerate()).map(move |(k, (size, at))| mixed[k / half] % size + at)
    }

    /// Sets `out` to the embeddings of the tokens `text[from..]`.
    fn fill(&self, text: &[u32], from: usize, out: &mut [f32]) -> Result<(), String> {
        /// The tokens that one thread reads at once.
        const TASK: usize = 16;
        let failed = Mutex::new(Ok(()));
        let tasks = out.chunks_mut(TASK * self.channels()).enumerate();
        in_parallel(tasks, |(k, out)| {
            let mut bytes = Vec::new();
            for (i, out) in out.chunks_mut(self.channels()).enumerate() {
                let rows = self.rows(text, from + k * TASK + i);
                for (row, out) in rows.zip(out.chunks_mut(self.dim)) {
                    if let Err(e) = self.row(row, &mut bytes, out) {
                        *failed.lock().unwrap() = Err(e);
                        return;
                    }
                }
            }
        });
        failed.into_inner().unwrap()
    }

    /// The bytes of a row in the file.
    fn row_bytes(&self) -> usize {
        match (&self.kept, self.dtype.as_str()) {
            (Some(kept), _) => kept.bytes(self.dim),
            (None, "F32") => 4 * self.dim,
            (None, "F8_E4M3") => self.dim,
            _ => 2 * self.dim,
        }
    }

    /// The file of row `row` and where in it the row starts.
    fn place(&self, row: u64) -> (usize, u64) {
        let k = self.shards.partition_point(|s| s.first + s.rows <= row);
        let s = &self.shards[k];
        (s.file, s.at + (row - s.first) * self.row_bytes() as u64)
    }

    /// Asks the disk for the rows of the tokens `text[from..]` and returns at
    /// once. The rows of a long prompt lie all over the table, 16 for each
    /// token of Qwen 4. So the model computes its first tokens while those of
    /// the later ones come.
    fn read_ahead(&self, text: &[u32], from: usize) {
        /// The tokens whose rows are there as soon without this.
        const FEW: usize = 64;
        if text.len().saturating_sub(from) <= FEW {
            return;
        }
        let places: Vec<_> = (from..text.len())
            .flat_map(|p| self.rows(text, p).map(|row| self.place(row)))
            .collect();
        let (files, bytes) = (self.files.clone(), self.row_bytes());
        let asked = self.asked.clone();
        let this = asked.fetch_add(1, Relaxed) + 1;
        // Without the thread each call of the model waits for its own rows.
        let _ = std::thread::Builder::new().spawn(move || {
            for (file, at) in places {
                // The disk works for the next prompt now.
                if asked.load(Relaxed) != this {
                    return;
                }
                crate::sys::read_soon(&files[file], at, bytes);
            }
        });
    }

    /// Reads row `row` into `out`.
    fn row(&self, row: u64, bytes: &mut Vec<u8>, out: &mut [f32]) -> Result<(), String> {
        let (file, at) = self.place(row);
        bytes.resize(self.row_bytes(), 0);
        crate::sys::read_exact_at(&self.files[file], bytes, at).map_err(|e| {
            format!(
                "cannot read the table of n-gram embeddings: {}",
                crate::io_message(&e)
            )
        })?;
        if let Some(kept) = &self.kept {
            out.copy_from_slice(&kept.values(bytes));
            return Ok(());
        }
        match self.dtype.as_str() {
            "F32" => (out.iter_mut().zip(bytes.as_chunks().0))
                .for_each(|(x, &b)| *x = f32::from_le_bytes(b)),
            "F8_E4M3" => (out.iter_mut().zip(bytes.iter()))
                .for_each(|(x, &b)| *x = fp8_to_f32(b) * self.scale),
            dtype => {
                let half = if dtype == "BF16" {
                    bf16_to_f32
                } else {
                    f16_to_f32
                };
                (out.iter_mut().zip(bytes.as_chunks().0))
                    .for_each(|(x, &b)| *x = half(u16::from_le_bytes(b)));
            }
        }
        Ok(())
    }

    /// The embeddings of a batch of `rows` rows of tokens, each a text of
    /// its own.
    pub fn batch(&self, idx: &[f64], rows: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0; idx.len() * self.channels()];
        let t = idx.len() / rows;
        for (row, out) in idx.chunks(t).zip(out.chunks_mut(t * self.channels())) {
            let text: Vec<u32> = row.iter().map(|&k| k as u32).collect();
            self.fill(&text, 0, out)?;
        }
        Ok(out)
    }
}

/// The text that a model with a KV cache has read so far, for the n-grams of
/// the tokens that it is given next.
pub(crate) struct Reader<'a> {
    table: &'a Table,
    text: Vec<u32>,
    /// The texts of [`crate::Predict::save`], by slot.
    saved: Vec<Vec<u32>>,
    /// The embeddings of the tokens of the last [`Reader::fill`].
    pub values: Vec<f32>,
}

impl<'a> Reader<'a> {
    pub fn new(table: &'a Table) -> Reader<'a> {
        Reader {
            table,
            text: Vec::new(),
            saved: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Makes `tokens` the text, of which the model reads those from token
    /// `from` on next.
    pub fn window(&mut self, tokens: &[u32], from: usize) {
        self.text.clear();
        self.text.extend(tokens);
        self.table.read_ahead(&self.text, from);
    }

    /// Makes `token` the last one of the text, at position `pos`.
    pub fn next(&mut self, token: u32, pos: usize) {
        self.text.truncate(pos);
        self.text.push(token);
    }

    /// Sets the values to those of the `width` tokens from token `from`,
    /// with 0 after the end of the text.
    pub fn fill(&mut self, from: usize, width: usize) -> Result<(), String> {
        let c = self.table.channels();
        self.values.clear();
        self.values.resize(width * c, 0.0);
        let n = width.min(self.text.len().saturating_sub(from));
        self.table.fill(&self.text, from, &mut self.values[..n * c])
    }

    pub fn save(&mut self, slot: usize) {
        if self.saved.len() <= slot {
            self.saved.resize_with(slot + 1, Vec::new);
        }
        self.saved[slot].clone_from(&self.text);
    }

    pub fn keep_saves(&mut self, slots: &[usize]) {
        crate::sample::free_others(&mut self.saved, slots);
    }

    pub fn restore(&mut self, slot: usize) {
        self.text.clone_from(&self.saved[slot]);
    }
}
