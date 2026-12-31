//! Checkpoints: trained params and optimizer state in a file.
//!
//! A checkpoint starts with a text header of one line per item, ended by a
//! line `end`:
//!
//! ```text
//! frugl checkpoint 1
//! step 200
//! vocab 30 10 32 97 98 ...
//! param wte f32 32 32
//! param wpe f32 16 32
//! ...
//! state m.wte f32 32 32
//! ...
//! end
//! ```
//!
//! `step` is the number of steps trained. `vocab` gives the number of
//! characters, then each character as a decimal Unicode code point, in
//! token order. A model trained on token files has no `vocab` line. Each
//! `param` and `state` line gives a tensor's name, its dtype (always `f32`)
//! and its shape, which is empty for a scalar. The params are the program's
//! root params and the states its optimizer state, in the order of the
//! training step. The gradient sums of a program that accumulates gradients
//! are not saved: the first batch of the next step starts them again. Right
//! after the `end` line come the values of every
//! tensor in header order, each row-major, as raw little-endian f32.
//!
//! A LoRA run on CUDA whose gradients did not fit f16 with the first scale also
//! has a line `scale 32768` after `step`: the smaller scale that it goes on with.
//!
//! A run with `freeze` and `model ... from` leaves out the frozen params that
//! it took from the model's file. The header then has these lines after
//! `vocab`:
//!
//! ```text
//! base 1b2e8d1c3f0a5b77
//! frozen wte q4 32 32
//! ```
//!
//! `base` is the hash of the params left out, as a learned file has it (see
//! `learned.rs`). Each `frozen` line names one, with the dtype that the run
//! stored it in and its shape. Reading the checkpoint takes the values from
//! the model's file and rounds them to that dtype, so they are those that the
//! run used. Runs that stored the param in different dtypes one after another
//! give each, as in `q4,bf16`.
//!
//! The file in a `model ... from "file"` clause holds the params a run
//! starts from. It is a frugl checkpoint, whose step and optimizer state are
//! not used, or a GPT-2 model file in the format of llm.c's
//! `train_gpt2.py`: a header of 256 little-endian `i32` holding the magic
//! number 20240326, the version (3 for f32 values, 5 for bf16), maxT, V, L,
//! NH, C and Vp, then the 16 GPT-2 tensors in llm.c's order, each
//! row-major. The program's root params must be those 16 tensors, in that
//! order and with the same shapes.
//!
//! The file can also be a safetensors file. One that
//! [`Trainer::write_safetensors`] wrote with frugl's names holds a tensor
//! for each root param, under the param's name, and a model trained on
//! text keeps its characters in the metadata `frugl.vocab`, as code
//! points. A Hugging Face GPT-2 model file, such as `model.safetensors` of
//! `openai-community/gpt2`, names its tensors `wte.weight`,
//! `h.0.attn.c_attn.weight` and so on, maybe after `transformer.`, and
//! stores each linear weight as `[in, out]`, the transpose of frugl's
//! `[out, in]`. Its root params must be GPT-2's as for llm.c. The rows of
//! `wte` up to Vp are zeros, as in llm.c.
//!
//! A program whose params name their tensors with `from`, as in
//! `param up_w: f32[L, H, C] = normal(0.02) from "model.layers.{}.up.weight"`,
//! reads any other safetensors file by those names, such as a Hugging Face
//! Llama model. A name with `{}` stands for one tensor for each index of
//! the param's first axis, and one with several, as in
//! `"model.layers.{}.mlp.experts.{}.up_proj.weight"`, for one tensor for
//! each index of as many first axes. A param without a name reads the tensor
//! with its own name. [`Trainer::write_safetensors`] writes the same
//! names.
//!
//! The file can also be a safetensors index, such as a Hugging Face
//! model's `model.safetensors.index.json`, for weights split across
//! several safetensors files. The params are read from those files as
//! from one. A safetensors file with only the params that a run trained is
//! described in `learned.rs`.

use crate::adapter::is_peft;
use crate::grams;
use crate::hf::{Rounded, Small, other_part};
use crate::learned::{BASE_KEY, Base, BaseHash, Frozen, STEP_KEY, places};
use crate::lora::{ReadParam, Update, merged};
use crate::native::{Fnv, in_parallel};
use crate::parts::{is_own, unsaved};
use crate::quantized;
use crate::safetensors::{
    self, Out, SafeTensors, TensorInfo, Values, bf16_to_f32, is_index, is_safetensors,
};
use crate::sample::{SamplePlan, stored_dtypes};
use crate::weights::{OnDisk, Seen, Written};
use crate::{FIRST_SCALE, Files, Saves, Trainer, Vocab, Weights, io_message, tell, write_file};
use frugl_front::LOW;
use frugl_interp::{
    Env, Float, Tensor, check_env, init_tensor, persistents, round_values, to_bf16,
};
use frugl_ir::{DType, Graph, Init, ParamInfo, ParamSource, Persistent, QBLOCK, TensorType};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Trained params and optimizer state, and the step and vocabulary they
/// belong to.
#[derive(Clone, PartialEq, Debug)]
pub struct Checkpoint {
    /// The number of steps trained.
    pub step: u64,
    /// The characters of the text data, or `None` for token files.
    pub vocab: Option<Vocab>,
    pub params: Vec<Saved>,
    pub states: Vec<Saved>,
}

/// One saved tensor.
#[derive(Clone, PartialEq, Debug)]
pub struct Saved {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: SavedData,
}

/// The values of a saved tensor, row-major, in the type the file holds
/// them in: f32, or bf16 as it is in the file, so that a model that
/// stores its params in bf16 gets their exact bits and the params of a
/// bf16 file take half the memory until they are used. f16 values are
/// read as f32, which holds them exactly.
#[derive(Clone, PartialEq, Debug)]
pub enum SavedData {
    F32(Vec<f32>),
    /// The bits of each bf16 value.
    Bf16(Vec<u16>),
}

impl Default for SavedData {
    fn default() -> SavedData {
        SavedData::F32(Vec::new())
    }
}

impl FromIterator<f32> for SavedData {
    fn from_iter<I: IntoIterator<Item = f32>>(it: I) -> SavedData {
        SavedData::F32(it.into_iter().collect())
    }
}

impl From<Vec<f32>> for SavedData {
    fn from(v: Vec<f32>) -> SavedData {
        SavedData::F32(v)
    }
}

impl SavedData {
    pub fn len(&self) -> usize {
        match self {
            SavedData::F32(v) => v.len(),
            SavedData::Bf16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values as f32. bf16 values widen exactly.
    pub fn to_f32(&self) -> Cow<'_, [f32]> {
        self.part(0..self.len())
    }

    /// The values in `range` as f32.
    pub(crate) fn part(&self, range: Range<usize>) -> Cow<'_, [f32]> {
        match self {
            SavedData::F32(v) => Cow::Borrowed(&v[range]),
            SavedData::Bf16(v) => v[range].iter().map(|&b| bf16_to_f32(b)).collect(),
        }
    }

    /// As [`SavedData::to_f32`], without a copy of f32 values.
    pub fn into_f32(self) -> Vec<f32> {
        match self {
            SavedData::F32(v) => v,
            SavedData::Bf16(v) => v.iter().map(|&b| bf16_to_f32(b)).collect(),
        }
    }

    /// The values as bf16: f32 values are rounded to nearest even, and
    /// bf16 values stay as they are.
    pub fn into_bf16(self) -> SavedData {
        match self {
            SavedData::F32(v) => SavedData::Bf16(v.iter().map(|&x| to_bf16(x)).collect()),
            bf16 => bf16,
        }
    }

    /// The values as one [`Piece`].
    pub fn piece(&self) -> Piece<'_> {
        match self {
            SavedData::F32(v) => Piece::F32(v),
            SavedData::Bf16(v) => Piece::Bf16(v),
        }
    }

    /// Appends `more`. The values stay bf16 while both are bf16, and
    /// become f32 otherwise.
    fn extend(&mut self, more: Piece) {
        match (&mut *self, more) {
            (SavedData::Bf16(a), Piece::Bf16(b)) => a.extend(b),
            (SavedData::F32(a), more) => more.extend_f32(a),
            (SavedData::Bf16(_), more) => {
                let mut a = std::mem::take(self).into_f32();
                more.extend_f32(&mut a);
                *self = SavedData::F32(a);
            }
        }
    }
}

/// Some of the values of a tensor, in order, in the type a file holds
/// them in, as [`SavedData`] holds them.
#[derive(Clone, Copy, Debug)]
pub enum Piece<'a> {
    F32(&'a [f32]),
    /// The bits of each bf16 value.
    Bf16(&'a [u16]),
}

impl<'a> Piece<'a> {
    pub fn len(&self) -> usize {
        match self {
            Piece::F32(v) => v.len(),
            Piece::Bf16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The first `k` values and the others.
    pub fn split_at(&self, k: usize) -> (Self, Self) {
        match *self {
            Piece::F32(v) => (Piece::F32(&v[..k]), Piece::F32(&v[k..])),
            Piece::Bf16(v) => (Piece::Bf16(&v[..k]), Piece::Bf16(&v[k..])),
        }
    }

    /// The values in pieces of `k`, the last maybe shorter.
    pub fn chunks(self, k: usize) -> impl Iterator<Item = Piece<'a>> {
        let n = self.len();
        (0..n)
            .step_by(k)
            .map(move |at| self.split_at(at).1.split_at(k.min(n - at)).0)
    }

    /// Appends the values to `out` as f32. bf16 values widen exactly.
    pub fn extend_f32(&self, out: &mut Vec<f32>) {
        match self {
            Piece::F32(v) => out.extend_from_slice(v),
            Piece::Bf16(v) => out.extend(v.iter().map(|&b| bf16_to_f32(b))),
        }
    }
}

/// Files and for each matrix of a param the file and the byte where its blocks
/// start.
type Blocks = (Vec<std::fs::File>, Vec<(usize, u64)>);

/// Saved params, and maybe optimizer state, that a run starts from. The
/// run takes their values one tensor at a time with
/// [`Trainer::start_value`].
pub(crate) struct Start {
    pub(crate) params: Params,
    /// The optimizer state, or `None` to start from its initial values.
    states: Option<Params>,
    /// The seed of a run that starts from given params. A param that they
    /// do not hold starts from its init, drawn with this seed. A run that
    /// resumes a checkpoint has none and needs every param.
    seed: Option<u64>,
    /// The scales of each int8 state, kept from storing its codes.
    scales: Vec<Option<Vec<f32>>>,
    /// The number of params taken.
    pub(crate) params_used: usize,
    /// The scale of the gradients to go on with, if it is not the first.
    pub(crate) scale: Option<f32>,
}

impl Start {
    /// Whether the optimizer states have saved values.
    pub(crate) fn resumes(&self) -> bool {
        self.states.is_some()
    }

    /// The start of a run with `seed` from `params` and fresh optimizer
    /// state, for a step that stores `int8` of its states in int8.
    pub(crate) fn from(params: Params, seed: u64, int8: usize) -> Start {
        Start {
            params,
            states: None,
            seed: Some(seed),
            scales: vec![None; int8],
            params_used: 0,
            scale: None,
        }
    }
}

/// What [`Trainer::write_gguf`] wrote.
pub struct Gguf {
    /// The lines of [`Trainer::write_merged`].
    pub merged: Vec<String>,
    /// The matrices that are not f16.
    rounded: Vec<Rounded>,
}

/// The params of a model file, as [`Trainer::open_from`] gives them. Those
/// of a safetensors file stay in the file until a sampler or run takes
/// them, and then go into its memory a piece at a time, so loading a model
/// never holds its params twice.
pub struct Params {
    held: Vec<Held>,
    /// Whether they are the text model's in a multimodal model's file.
    pub(crate) multimodal: bool,
    /// Those that a checkpoint left out and its model's file gives. `None`
    /// for params that are not a checkpoint's to resume, which a run finds
    /// again in the file they came from.
    pub(crate) frozen: Option<Vec<Frozen>>,
    /// The base model that the config of an adapter names, for the config of
    /// what a run learns from there.
    pub(crate) base_model: Option<String>,
    /// Where the files come from that are not here.
    files: Option<Arc<dyn Files>>,
    /// The values at the [`places`] of the params that [`Params::bring`] gave.
    seen: HashMap<String, Vec<f32>>,
    /// The hashes that need those values.
    hashes: Vec<LateHash>,
    /// The states of the `train` block that a checkpoint holds beside them.
    states: Option<Box<Params>>,
}

/// A hash that [`Params::bring`] sets: that of each of these params, given
/// with the number of its tensors.
struct LateHash {
    of: Vec<(String, usize)>,
    hash: BaseHash,
    /// What it has to be, and the error if it is not.
    want: Option<(BaseHash, String)>,
}

enum Held {
    Read(Vec<Saved>),
    File(SafeTensors<std::fs::File>, Vec<FileParam>),
}

/// A param in a safetensors file: the tensors that hold it, one after
/// another.
pub(crate) struct FileParam {
    name: String,
    shape: Vec<usize>,
    tensors: Vec<TensorInfo>,
}

/// A param or optimizer state that a run or sampler takes from [`Params`].
pub(crate) struct Param<'a> {
    values: Taken<'a>,
    /// The dtypes that its values are rounded to, one after another.
    stored: &'a [DType],
}

enum Taken<'a> {
    Data(SavedData),
    File(&'a mut SafeTensors<std::fs::File>, &'a [TensorInfo]),
}

impl From<Vec<Saved>> for Params {
    fn from(params: Vec<Saved>) -> Params {
        Params {
            held: vec![Held::Read(params)],
            multimodal: false,
            frozen: None,
            base_model: None,
            files: None,
            seen: HashMap::new(),
            hashes: Vec::new(),
            states: None,
        }
    }
}

impl Held {
    fn names(&self) -> Vec<&str> {
        self.shapes().into_iter().map(|p| p.0).collect()
    }

    /// The name and shape of each param.
    fn shapes(&self) -> Vec<(&str, &[usize])> {
        match self {
            Held::Read(v) => v.iter().map(|s| (&s.name[..], &s.shape[..])).collect(),
            Held::File(_, v) => v.iter().map(|p| (&p.name[..], &p.shape[..])).collect(),
        }
    }
}

impl Params {
    /// The params `params` of the open file `st`, whose values frugl must
    /// be able to read.
    pub(crate) fn in_file(
        st: SafeTensors<std::fs::File>,
        params: Vec<FileParam>,
    ) -> Result<Params, String> {
        for t in params.iter().flat_map(|p| &p.tensors) {
            safetensors::check_readable(t)?;
        }
        Ok(Params {
            held: vec![Held::File(st, params)],
            multimodal: false,
            frozen: None,
            base_model: None,
            files: None,
            seen: HashMap::new(),
            hashes: Vec::new(),
            states: None,
        })
    }

    /// The params `params` of a part of the model in the safetensors file or
    /// index at `path`, from the tensors that `from` names for them. The
    /// file's other tensors stay unread. It must hold every param.
    pub(crate) fn of_part(
        path: &Path,
        params: &[ParamInfo],
        from: &[(String, String)],
    ) -> Result<Params, String> {
        let io = |e: std::io::Error| io_message(&e);
        let mut head = Vec::new();
        let mut file = std::fs::File::open(path).map_err(io)?;
        (&mut file).take(9).read_to_end(&mut head).map_err(io)?;
        let st = match is_index(&head) {
            true => SafeTensors::open_index(path)?,
            false => {
                let len = file.metadata().map_err(io)?.len();
                SafeTensors::new(file, len)?
            }
        };
        let params = params.iter().map(|p| {
            let (names, shape) = file_tensors(from, p);
            file_param(&st, p, &names, &shape)?.ok_or_else(|| {
                format!(
                    "the file has no `{}`, which param `{}` names",
                    names[0], p.name
                )
            })
        });
        let params = params.collect::<Result<_, _>>()?;
        Params::in_file(st, params)
    }

    /// Names the base model of an adapter that a run learns from these, unless
    /// they come from an adapter whose config names it.
    pub fn name_base(&mut self, model: Option<String>) {
        self.base_model = self.base_model.take().or(model);
    }

    /// The number of params.
    pub fn len(&self) -> usize {
        self.names().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The names of the params.
    pub fn names(&self) -> Vec<&str> {
        self.held.iter().flat_map(Held::names).collect()
    }

    /// The params with their values in memory.
    pub fn read(mut self) -> Result<Vec<Saved>, String> {
        let shapes: Vec<_> = (self.held.iter().flat_map(Held::shapes))
            .map(|(name, shape)| (name.to_string(), shape.to_vec()))
            .collect();
        let mut out = Vec::with_capacity(shapes.len());
        for (name, shape) in shapes {
            let x = self.take("param", &name, &shape)?;
            let data = x.expect("the name is one of the params").into_data()?;
            out.push(Saved { name, shape, data });
        }
        Ok(out)
    }

    /// As [`Params::read`], with the states that a checkpoint holds after them.
    pub fn read_all(mut self) -> Result<Vec<Saved>, String> {
        let states = self.states.take();
        let mut all = self.read()?;
        if let Some(states) = states {
            all.extend(states.read()?);
        }
        Ok(all)
    }

    /// Whether they come with the state `name` of the `train` block.
    pub(crate) fn has_state(&self, name: &str) -> bool {
        let beside = self.states.as_ref().and_then(|s| s.shape(name));
        beside.or_else(|| self.shape(name)).is_some()
    }

    /// Takes the state `name` of the `train` block, from the states of a
    /// checkpoint or from a file of weights that holds it among them.
    pub(crate) fn take_state(
        &mut self,
        name: &str,
        shape: &[usize],
    ) -> Result<Option<Param<'_>>, String> {
        let beside = (self.states.as_deref()).is_some_and(|s| s.shape(name).is_some());
        let from = match beside {
            true => self.states.as_mut().expect("it holds the state"),
            false => self,
        };
        from.take("state", name, shape)
    }

    /// Adds to `key` what the params are made from and gives the bytes of it.
    /// `None` if some are not in files, or are rounded on their way from them.
    pub(crate) fn made_from(&self, key: &mut Fnv) -> Option<u64> {
        let mut bytes = 0;
        for held in &self.held {
            let Held::File(st, params) = held else {
                return None;
            };
            for p in params {
                key.write(format!("{} {:?} {:?}", p.name, p.shape, p.tensors).as_bytes());
                bytes += p.tensors.iter().map(TensorInfo::file_bytes).sum::<u64>();
            }
            st.made_from(key).ok()?;
        }
        self.frozen.is_none().then_some(bytes)
    }

    /// The shape of param `name`.
    fn shape(&self, name: &str) -> Option<&[usize]> {
        let mut all = self.held.iter().flat_map(Held::shapes);
        all.find(|p| p.0 == name).map(|p| p.1)
    }

    /// Keeps only the params whose name `keep` takes.
    pub(crate) fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        for held in &mut self.held {
            match held {
                Held::Read(v) => v.retain(|s| keep(&s.name)),
                Held::File(_, v) => v.retain(|p| keep(&p.name)),
            }
        }
    }

    /// Adds the params of `more`, which must have other names.
    pub(crate) fn append(&mut self, more: Params) {
        self.held.extend(more.held);
        self.multimodal |= more.multimodal;
        self.files = self.files.take().or(more.files);
        self.hashes.extend(more.hashes);
        self.states = self.states.take().or(more.states);
    }

    /// The bytes to download, and those of the largest file.
    pub fn downloads(&self) -> (u64, u64) {
        let mut bytes = (0, 0);
        for held in &self.held {
            let Held::File(st, params) = held else {
                continue;
            };
            let used: HashSet<_> = (params.iter().flat_map(|p| &p.tensors))
                .filter_map(|t| st.later.get(st.file_of(t).ok()?))
                .collect();
            for (_, n) in used {
                bytes = (bytes.0 + n, bytes.1.max(*n));
            }
        }
        bytes
    }

    /// The bytes that the disk needs free for the largest file to download,
    /// which takes the place of what a run before left.
    pub fn room(&self) -> u64 {
        let left = self.files.as_ref().map_or(0, |f| f.left());
        self.downloads().1.saturating_sub(left)
    }

    /// What the files are of that are not here, if any.
    pub(crate) fn model(&self) -> Option<String> {
        self.files.as_ref().map(|f| f.model())
    }

    /// Adds to `key` what param `name` of type `ty` is made from. False if that is
    /// not the model whose files are not all here.
    pub(crate) fn comes(&self, name: &str, ty: DType, key: &mut Fnv) -> bool {
        let found = self.held.iter().find_map(|held| match held {
            Held::File(st, params) if !st.later.is_empty() => {
                Some((st, params.iter().find(|p| p.name == name)?))
            }
            _ => None,
        });
        let Some((st, p)) = found else {
            return false;
        };
        key.write(format!(" {name} {:?} {:?}", p.shape, p.tensors).as_bytes());
        let frozen = self.frozen.iter().flatten().find(|f| f.name == name);
        // Rounding again to the type that it had changes nothing.
        let rounded = frozen.map_or(&[][..], |f| &f.stored);
        if rounded.iter().any(|&d| d != ty) {
            key.write(format!(" {rounded:?}").as_bytes());
        }
        p.tensors.iter().all(|t| st.key_of(t, key).is_ok())
    }

    /// Passes the params of a model whose files are not all here to `store`, a
    /// tensor at a time in the order of the files, so that one download at a time
    /// is on the disk, or at most `piece` bytes of one. `store` gets the name, the
    /// values that the tensor holds of the param, whether they are the last of it
    /// and what reads them, and gives what it wrote to the disk. The params go from
    /// `self`. Gives their names. A file that `stored` has is not needed again.
    pub(crate) fn bring(
        &mut self,
        mut stored: Option<&mut OnDisk>,
        piece: u64,
        mut store: impl FnMut(&str, Range<usize>, bool, &ReadRange) -> Result<Vec<Written>, String>,
    ) -> Result<HashSet<String>, String> {
        let mut done = HashSet::new();
        let Some(files) = self.files.take() else {
            return Ok(done);
        };
        for held in &mut self.held {
            let Held::File(st, params) = held else {
                continue;
            };
            if st.later.is_empty() {
                continue;
            }
            let mut parts = Vec::new();
            for p in &*params {
                let mut at = 0;
                for t in &p.tensors {
                    let len = t.shape.iter().product::<usize>();
                    // Its factors lie in another part of the file than its codes.
                    if piece < u64::MAX
                        && !matches!(
                            t.packed.as_deref(),
                            None | Some(quantized::Packed::PlusOne(_))
                        )
                    {
                        let most = st.later.iter().map(|f| f.1).max().unwrap_or(0);
                        return Err(format!(
                            "`{}` is quantized, so its file has to come whole and the disk has no \
                             room for that. Free {} beside the weights of this run",
                            t.name,
                            frugl_plan::fmt_bytes(most)
                        ));
                    }
                    parts.push((st.file_of(t)?, p, t, at..at + len));
                    at += len;
                }
            }
            parts.sort_by_key(|p| p.0);
            let mut left: HashMap<&str, usize> =
                (params.iter().map(|p| (&p.name[..], p.tensors.len()))).collect();
            let mut seen: HashMap<&str, BTreeMap<usize, Vec<f32>>> = HashMap::new();
            let rounded = |name: &str| {
                let frozen = self.frozen.iter().flatten().find(|f| f.name == name);
                frozen.map_or(&[][..], |f| &f.stored)
            };
            let all = parts.chunk_by(|a, b| a.0 == b.0).count();
            if let Some(s) = stored.as_ref().filter(|s| s.count() > 0) {
                let (n, at) = (s.count(), s.path().display());
                let _ = tell(&format!("  {n} of {all} files are stored in {at} already"));
            }
            let began = std::time::Instant::now();
            for (i, of_file) in parts.chunk_by(|a, b| a.0 == b.0).enumerate() {
                let k = of_file[0].0;
                let (file, bytes) = st.later[k].clone();
                let file = &file[..];
                // Whether all that the file gives lies on the disk.
                let lies = (of_file.iter())
                    .all(|(_, p, _, at)| (stored.iter()).any(|s| s.holds(&p.name, at.start)));
                let there = stored.as_ref().filter(|_| lies).and_then(|s| s.get(file));
                let gives = (of_file.iter())
                    .map(|(_, p, _, range)| there?.get(&(p.name.clone(), range.start)))
                    .collect::<Option<Vec<_>>>();
                if let Some(gives) = gives {
                    for ((_, p, _, range), values) in of_file.iter().zip(gives) {
                        *left.get_mut(&p.name[..]).expect("it has this tensor") -= 1;
                        let seen = seen.entry(&p.name).or_default();
                        seen.insert(range.start, values.clone());
                    }
                    continue;
                }
                let (mut gave, mut wrote) = (Seen::new(), Vec::new());
                // Where each tensor starts in the file and the bytes of a value.
                let lie: Vec<(u64, u64)> = (of_file.iter())
                    .map(|(_, _, t, range)| {
                        (st.place(t).1, t.file_bytes() / range.len().max(1) as u64)
                    })
                    .collect();
                let mut some = vec![Vec::new(); of_file.len()];
                for part in pieces(
                    bytes,
                    piece,
                    of_file.iter().zip(&lie).map(|(x, l)| (x.3.len(), *l)),
                ) {
                    let head = match (bytes, piece) {
                        (0, _) => None,
                        (_, u64::MAX) => Some(files.bring(file)?),
                        _ => Some(files.piece(file, part.clone())?),
                    };
                    let head = head.map(|f| st.replace(k, f));
                    for (((_, p, t, range), &(at, size)), some) in
                        of_file.iter().zip(&lie).zip(&mut some)
                    {
                        let value = |b: u64| (b.saturating_sub(at) / size.max(1)) as usize;
                        let of = value(part.start)..value(part.end).min(range.len());
                        // One without values is in the last piece.
                        let ends = part.end >= at + range.len() as u64 * size;
                        if of.is_empty() && !(range.is_empty() && part.end >= bytes) {
                            continue;
                        }
                        let name = &p.name[..];
                        let rounded = rounded(name);
                        let to_go = left.get_mut(name).expect("it has this tensor");
                        *to_go -= ends as usize;
                        let all = range.start + of.start..range.start + of.end;
                        wrote.extend(store(name, all, *to_go == 0, &|r| {
                            let r = r.start - range.start..r.end - range.start;
                            let mut x = st.read_across(std::slice::from_ref(t), r)?;
                            rounded.iter().for_each(|&d| round_parts(d, &mut x));
                            Ok(x)
                        })?);
                        for r in places(range.len()) {
                            let r = r.start.max(of.start)..r.end.min(of.end);
                            if !r.is_empty() {
                                some.extend(st.read_range(t, r)?);
                            }
                        }
                    }
                    // An open file would keep its room after it is deleted.
                    head.map(|h| st.replace(k, h));
                }
                if bytes > 0 && piece < u64::MAX {
                    files.check()?;
                }
                for ((_, p, _, range), some) in of_file.iter().zip(some) {
                    if lies {
                        gave.insert((p.name.clone(), range.start), some.clone());
                    }
                    seen.entry(&p.name).or_default().insert(range.start, some);
                }
                if let Some(s) = stored.as_mut().filter(|_| lies && bytes > 0) {
                    s.add(file, &wrote, gave);
                }
                if bytes > 0 {
                    let minutes = began.elapsed().as_secs_f64() / 60.0;
                    let _ = tell(&format!(
                        "  {} of {all} files after {minutes:.1} minutes",
                        i + 1
                    ));
                }
            }
            for (name, some) in seen {
                let some = some.into_values().flatten().collect();
                self.seen.insert(name.to_string(), some);
                done.insert(name.to_string());
            }
        }
        files.end();
        for h in std::mem::take(&mut self.hashes) {
            let found = self.hash(&h.of)?;
            if let Some((_, e)) = h.want.filter(|w| w.0.get() != Some(&found)) {
                return Err(e);
            }
            let _ = h.hash.set(found);
        }
        self.retain(|name| !done.contains(name));
        Ok(done)
    }

    /// The hash of the values at the [`places`] of each of the params `of`,
    /// given with the number of its tensors.
    fn hash(&mut self, of: &[(String, usize)]) -> Result<String, String> {
        let mut hash = Fnv::default();
        for (name, tensors) in of {
            let values = (self.values_at_places(name, *tensors)?)
                .ok_or_else(|| format!("no file holds param `{name}`"))?;
            hash.write(name.as_bytes());
            for v in values {
                hash.write(&v.to_bits().to_le_bytes());
            }
        }
        Ok(format!("{:016x}", hash.0))
    }

    /// As [`Params::hash`], but if files are still to come, [`Params::bring`]
    /// sets it. That fails with `want` if it is not the hash given there.
    pub(crate) fn hash_later(
        &mut self,
        of: Vec<(String, usize)>,
        want: Option<(&BaseHash, String)>,
    ) -> Result<BaseHash, String> {
        let hash = BaseHash::default();
        let want = want.map(|(h, e)| (h.clone(), e));
        if self.files.is_none() {
            let found = self.hash(&of)?;
            if let Some((_, e)) = want.filter(|w| w.0.get() != Some(&found)) {
                return Err(e);
            }
            let _ = hash.set(found);
            return Ok(hash);
        }
        let names = self.names();
        if let Some((name, _)) = of.iter().find(|(name, _)| !names.contains(&&name[..])) {
            return Err(format!("no file holds param `{name}`"));
        }
        self.hashes.push(LateHash {
            of,
            hash: hash.clone(),
            want,
        });
        Ok(hash)
    }

    /// The values at the [`places`] of each of the `tensors` tensors of
    /// equal size that make up param `name` in a model file, or `None` if
    /// there is no such param.
    pub(crate) fn values_at_places(
        &mut self,
        name: &str,
        tensors: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        if let Some(values) = self.seen.get(name) {
            return Ok(Some(values.clone()));
        }
        for held in &mut self.held {
            let mut out = Vec::new();
            match held {
                Held::Read(v) => {
                    let Some(s) = v.iter().find(|s| s.name == name) else {
                        continue;
                    };
                    let size = (s.data.len() / tensors).max(1);
                    for tensor in s.data.piece().chunks(size) {
                        for r in places(tensor.len()) {
                            let values = tensor.split_at(r.start).1.split_at(r.len()).0;
                            values.extend_f32(&mut out);
                        }
                    }
                }
                Held::File(st, v) => {
                    let Some(p) = v.iter().find(|p| p.name == name) else {
                        continue;
                    };
                    // A checkpoint has a param as one tensor, which holds
                    // those of a safetensors file one after another.
                    let parts = (tensors / p.tensors.len()).max(1);
                    for t in &p.tensors {
                        // A file means the same values however a program keeps them.
                        let t = match t.packed.as_deref() {
                            Some(quantized::Packed::Codes(whole)) => whole,
                            _ => t,
                        };
                        let size = t.shape.iter().product::<usize>() / parts;
                        for at in (0..parts).map(|i| i * size) {
                            for r in places(size) {
                                out.extend(st.read_range(t, at + r.start..at + r.end)?);
                            }
                        }
                    }
                }
            }
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// The values `range` of param `name`, whole blocks of a quantized one.
    /// Of a param in a file it reads no others.
    fn part(&mut self, name: &str, range: Range<usize>) -> Result<Vec<f32>, String> {
        let held = self.held.iter_mut().find(|h| h.names().contains(&name));
        let mut out = match held.ok_or_else(|| format!("there is no param `{name}`"))? {
            Held::Read(v) => {
                let mut own = v.iter().filter(|s| s.name == name);
                own.next()
                    .map_or_else(Vec::new, |s| s.data.part(range).into_owned())
            }
            Held::File(st, v) => {
                let mut out = Vec::with_capacity(range.len());
                let mut at = 0;
                for t in v.iter().filter(|p| p.name == name).flat_map(|p| &p.tensors) {
                    let n = t.shape.iter().product::<usize>();
                    let (from, to) = (range.start.max(at), range.end.min(at + n));
                    match to.saturating_sub(from) {
                        0 => {}
                        all if all == n => st.read_pieces(t, |p| p.extend_f32(&mut out))?,
                        _ => out.extend(st.read_range(t, from - at..to - at)?),
                    }
                    at += n;
                }
                out
            }
        };
        let frozen = self.frozen.iter().flatten().find(|f| f.name == name);
        for &dtype in frozen.iter().flat_map(|f| &f.stored) {
            round_parts(dtype, &mut out);
        }
        Ok(out)
    }

    /// Whether the files hold the experts of `plan` as the plan stores them, so
    /// that they can stay there while the model runs.
    pub fn hold_experts(&self, plan: &SamplePlan) -> bool {
        let (_, p, _) = &plan.models[0];
        !p.host.is_empty()
            && p.host.iter().all(|&b| {
                let (table, buf) = (p.table(b), p.buffer(b));
                table.is_some_and(|t| {
                    let blocks = self.blocks_of(&buf.name, buf.dtype, t.elems);
                    matches!(blocks, Ok(Some(_)))
                })
            })
    }

    /// The bytes a second that this computer reads of the file with the most
    /// bytes, in pieces from all over it. `None` if it cannot be read.
    pub fn disk_speed(&self) -> Option<f64> {
        let files = self.held.iter().filter_map(|h| match h {
            Held::File(st, _) => st.largest(),
            Held::Read(_) => None,
        });
        let (file, bytes) = files.max_by_key(|f| f.1)?;
        crate::native::disk_speed(file, bytes)
    }

    /// The files that hold param `name` as blocks of `dtype`, and for each of its
    /// matrices of `elems` values the file and the byte where its blocks start.
    /// `None` if no file holds them so.
    pub(crate) fn blocks_of(
        &self,
        name: &str,
        dtype: DType,
        elems: usize,
    ) -> Result<Option<Blocks>, String> {
        let held = self.held.iter().find(|h| h.names().contains(&name));
        let Some(Held::File(st, params)) = held else {
            return Ok(None);
        };
        let blocks = Some(&quantized::Packed::Blocks(dtype));
        let mut files: Vec<std::fs::File> = Vec::new();
        let (mut at, mut of) = (Vec::new(), HashMap::new());
        for t in params
            .iter()
            .filter(|p| p.name == name)
            .flat_map(|p| &p.tensors)
        {
            let n = t.shape.iter().product::<usize>();
            if t.packed.as_deref() != blocks || n % elems != 0 {
                return Ok(None);
            }
            let (file, start) = st.place(t);
            if let Entry::Vacant(new) = of.entry(file) {
                new.insert(files.len());
                files.push(st.file(file).map_err(|e| io_message(&e))?);
            }
            let each = dtype.bytes(elems);
            at.extend((0..n / elems).map(|i| (of[&file], start + i as u64 * each)));
        }
        Ok(Some((files, at)))
    }

    /// Takes `name`, a `kind` that must have `shape`, or `None` if there is
    /// none of that name.
    pub(crate) fn take(
        &mut self,
        kind: &str,
        name: &str,
        shape: &[usize],
    ) -> Result<Option<Param<'_>>, String> {
        let Some(held) = self.held.iter_mut().find(|h| h.names().contains(&name)) else {
            return Ok(None);
        };
        let left_out = self.frozen.iter().flatten().find(|f| f.name == name);
        let stored = left_out.map_or(&[][..], |f| &f.stored);
        let values = match held {
            Held::Read(v) => {
                let Some(s) = v.iter_mut().find(|s| s.name == name) else {
                    return Ok(None);
                };
                check_shape(kind, name, &s.shape, shape)?;
                Taken::Data(std::mem::take(&mut s.data))
            }
            Held::File(st, v) => {
                let Some(p) = v.iter().find(|p| p.name == name) else {
                    return Ok(None);
                };
                check_shape(kind, name, &p.shape, shape)?;
                Taken::File(st, &p.tensors)
            }
        };
        Ok(Some(Param { values, stored }))
    }

    /// Takes the param `name`, which must be there and have `shape`.
    pub(crate) fn need(&mut self, name: &str, shape: &[usize]) -> Result<Param<'_>, String> {
        (self.take_state(name, shape)?)
            .ok_or_else(|| format!("the model file has no param `{name}`"))
    }
}

/// The most of a file that a run has on the disk at a time if there is no room for
/// all of it.
pub const PIECE: u64 = 1 << 30;

/// The parts of a file of `bytes` bytes that a run reads one after another, each
/// at most `piece` bytes. `tensors` has the values of each tensor that it reads,
/// where they start and the bytes of one. No part ends within a block of
/// values that are rounded together. Those of [`DType::Ternary`] are the longest.
fn pieces(
    bytes: u64,
    piece: u64,
    tensors: impl Iterator<Item = (usize, (u64, u64))>,
) -> Vec<Range<u64>> {
    if piece == u64::MAX || bytes == 0 {
        return vec![0..u64::MAX; 1];
    }
    let tensors: Vec<_> = tensors.collect();
    let (mut parts, mut at) = (Vec::new(), 0);
    while at < bytes {
        let mut end = bytes.min(at + piece);
        let cut = |t: &&(usize, (u64, u64))| t.1.0 < end && end < t.1.0 + t.0 as u64 * t.1.1;
        if let Some((_, (start, size))) = tensors.iter().find(cut) {
            end -= (end - start) % (DType::Ternary.block() as u64 * size);
        }
        parts.push(at..end);
        at = end;
    }
    parts
}

/// What takes the values of a param to store them.
pub(crate) trait Store {
    /// The type that it stores the values as.
    fn dtype(&self) -> DType;

    /// Takes the next values, in order.
    fn put(&mut self, piece: Piece);

    /// Takes all values from `read`, which gives those of a range. Every core
    /// reads some and stores them.
    fn put_all(&mut self, read: &ReadRange) -> Result<(), String> {
        self.put_part(0..usize::MAX, read)
    }

    /// As [`Store::put_all`] for the values `range`, whole blocks of a
    /// quantized param. Parts may come in any order.
    fn put_part(&mut self, range: Range<usize>, read: &ReadRange) -> Result<(), String>;
}

/// Gives the values of a param in a range.
pub(crate) type ReadRange<'a> = dyn Fn(Range<usize>) -> Result<Vec<f32>, String> + Sync + 'a;

impl Param<'_> {
    /// Stores the values in `to`. Reading a quantized tensor and quantizing
    /// one take longer than the disk, so every core does some of it.
    pub(crate) fn store(self, to: &mut impl Store) -> Result<(), String> {
        let into = to.dtype();
        match &self.values {
            Taken::File(st, tensors)
                if self.stored.is_empty()
                    && (into.is_quantized() || tensors.iter().any(|t| t.packed.is_some())) =>
            {
                to.put_all(&|range| st.read_across(tensors, range))
            }
            _ => self.pieces(into, |piece| to.put(piece)),
        }
    }

    /// Passes the values to `f` in pieces, in order, for a tensor that stores
    /// them as `into`.
    fn pieces(self, into: DType, mut f: impl FnMut(Piece)) -> Result<(), String> {
        // The tensor rounds the values itself. Without the same rounding
        // before it, it gets just what the run that saved the param got.
        let stored = match self.stored {
            [first @ .., last] if *last == into => first,
            all => all,
        };
        let mut wait = vec![Vec::new(); stored.len()];
        let mut f = |piece: Piece| round_pieces(stored, &mut wait, piece, &mut f);
        match self.values {
            Taken::Data(d) => {
                f(d.piece());
                Ok(())
            }
            Taken::File(st, tensors) => tensors.iter().try_for_each(|t| st.read_pieces(t, &mut f)),
        }
    }

    pub(crate) fn into_data(self) -> Result<SavedData, String> {
        match self.values {
            Taken::Data(d) if self.stored.is_empty() => Ok(d),
            Taken::File(st, tensors) if self.stored.is_empty() => read_param(st, tensors),
            _ => {
                // It stays bf16 until a piece is f32.
                let mut data = SavedData::Bf16(Vec::new());
                self.pieces(DType::F32, |p| data.extend(p))?;
                Ok(data)
            }
        }
    }
}

/// Passes `piece` to `f`, rounded to each dtype of `stored` in turn. Quantized
/// dtypes round whole blocks, so `wait` keeps the values of a block that is
/// not whole yet for each dtype.
fn round_pieces(stored: &[DType], wait: &mut [Vec<f32>], piece: Piece, f: &mut dyn FnMut(Piece)) {
    let ([dtype, stored @ ..], [now, wait @ ..]) = (stored, wait) else {
        return f(piece);
    };
    if let (Piece::Bf16(_), DType::BF16) = (piece, dtype) {
        return round_pieces(stored, wait, piece, f);
    }
    piece.extend_f32(now);
    let rest = match dtype.is_quantized() {
        true => now.split_off(now.len() / dtype.block() * dtype.block()),
        false => Vec::new(),
    };
    let whole = round_values(*dtype, std::mem::replace(now, rest));
    round_pieces(stored, wait, Piece::F32(&whole), f);
}

/// Rounds `x` to `dtype`, whole blocks of it on each core. The copies that
/// rounding makes are of a small part.
fn round_parts(dtype: DType, x: &mut [f32]) {
    in_parallel(x.chunks_mut(1 << 16), |x| {
        x.copy_from_slice(&round_values(dtype, x.to_vec()));
    });
}

/// The names that `from` gives the tensors of `p` in a file and the shape
/// of each, or else its own.
fn file_tensors(from: &[(String, String)], p: &ParamInfo) -> (Vec<String>, Vec<usize>) {
    let shape = &p.ty.shape;
    let (name, low) = match p.name.strip_suffix(LOW) {
        Some(name) => (name, LOW),
        None => (&p.name[..], ""),
    };
    let Some((_, from)) = from.iter().find(|t| t.0 == name) else {
        return (vec![p.name.clone()], shape.clone());
    };
    let (mut names, shape) =
        frugl_front::tensor_names(from, shape).expect("the compiler checks tensor names");
    names.iter_mut().for_each(|n| n.push_str(low));
    (names, shape)
}

/// Param `p` in the tensors `names` of `st`, each of shape `want`, or `None`
/// if the file has none of them.
fn file_param<R: Read + std::io::Seek>(
    st: &SafeTensors<R>,
    p: &ParamInfo,
    names: &[String],
    want: &[usize],
) -> Result<Option<FileParam>, String> {
    if names.iter().all(|n| st.get(n).is_none()) {
        return Ok(None);
    }
    let mut tensors = Vec::with_capacity(names.len());
    for name in names {
        let t = st
            .get(name)
            .ok_or_else(|| format!("the file has no `{name}`, which param `{}` names", p.name))?;
        if t.shape != want {
            return Err(format!(
                "`{name}` is {:?} in the file, param `{}` needs {want:?}",
                t.shape, p.name
            ));
        }
        tensors.push(t.clone());
    }
    Ok(Some(FileParam {
        name: p.name.clone(),
        shape: p.ty.shape.clone(),
        tensors,
    }))
}

/// The values of a param that `tensors` of `st` hold, one after another:
/// bf16 if they all are, and f32 otherwise.
fn read_param<R: Read + std::io::Seek>(
    st: &mut SafeTensors<R>,
    tensors: &[TensorInfo],
) -> Result<SavedData, String> {
    let n = tensors
        .iter()
        .map(|t| t.shape.iter().product::<usize>())
        .sum();
    let mut data = match tensors.iter().all(|t| t.dtype == "BF16") {
        true => SavedData::Bf16(Vec::with_capacity(n)),
        false => SavedData::F32(Vec::with_capacity(n)),
    };
    for t in tensors {
        st.read_pieces(t, |p| data.extend(p))?;
    }
    Ok(data)
}

fn check_shape(kind: &str, name: &str, saved: &[usize], shape: &[usize]) -> Result<(), String> {
    if saved != shape {
        return Err(format!(
            "{kind} `{name}` has shape {saved:?} in the checkpoint, {shape:?} in the program"
        ));
    }
    Ok(())
}

/// Whether `p` holds the low values of another param (see [`LOW`]).
pub(crate) fn is_low(p: &ParamInfo) -> bool {
    p.name.ends_with(LOW)
}

const MAGIC: &str = "frugl checkpoint 1";

/// The start of the files that a generated C model saves, which hold its
/// raw arena and are not checkpoints.
const C_MAGIC: &[u8] = b"FRUGLP01";

/// The step of the checkpoint at `path`, if it is one.
pub fn saved_step(path: &Path) -> Option<u64> {
    let mut lines = BufReader::new(std::fs::File::open(path).ok()?.take(64)).lines();
    let first = lines.next()?.ok()?;
    let step = lines.next()?.ok()?;
    let step = step.strip_prefix("step ").filter(|_| first == MAGIC)?;
    step.parse().ok()
}

/// The number of steps after which a run saved the file at `path`, a
/// checkpoint or a learned file. `None` if the file does not say it, as one
/// of another tool.
pub fn steps_of(path: &Path) -> Option<u64> {
    saved_step(path).or_else(|| {
        let st = SafeTensors::open(path).ok()?;
        st.meta(STEP_KEY)?.parse().ok()
    })
}

/// Whether a file that starts with the 9 bytes `head` holds a model.
pub(crate) fn is_model(head: &[u8]) -> bool {
    MAGIC.as_bytes().starts_with(head)
        || head.starts_with(&C_MAGIC[..4])
        || is_safetensors(head)
        || head.starts_with(&LLMC_MAGIC.to_le_bytes())
}

const C_SAVE: &str = "this file was saved by a generated C program (its --save or \
                      _save) and frugl reads only checkpoints written by `frugl train --save`";

/// One tensor of a checkpoint and where its values come from in the
/// persistent tensors of the training step, numbered in the order of
/// [`frugl_interp::persistents`].
pub(crate) struct Part {
    pub param: bool,
    pub name: String,
    pub shape: Vec<usize>,
    pub source: Source,
}

pub(crate) enum Source {
    /// An f32 tensor.
    Tensor(usize),
    /// State `k` of [`Trainer::stored`], whose codes and scales are these
    /// tensors. The checkpoint holds the f32 values they stand for.
    Int8 {
        k: usize,
        codes: usize,
        scales: usize,
    },
}

impl Checkpoint {
    pub fn write(&self, path: &Path) -> Result<(), String> {
        self.write_parts(None, path)
    }

    /// As [`Checkpoint::write`], without the params that `base` has.
    pub fn write_on(&self, base: &Base, path: &Path) -> Result<(), String> {
        self.write_parts(Some(base), path)
    }

    fn write_parts(&self, base: Option<&Base>, path: &Path) -> Result<(), String> {
        let tensors: Vec<_> = (self.params.iter().map(|s| (true, s)))
            .chain(self.states.iter().map(|s| (false, s)))
            .filter(|(param, s)| !(*param && base.is_some_and(|b| b.has(&s.name))))
            .collect();
        let heads: Vec<_> = (tensors.iter())
            .map(|(param, s)| (*param, s.name.as_str(), s.shape.as_slice()))
            .collect();
        write_parts(
            path,
            self.step,
            &self.vocab,
            base,
            None,
            &heads,
            |i, out| out(&tensors[i].1.data.to_f32()),
        )
    }

    /// Reads a checkpoint that holds every param.
    /// [`Trainer::open_checkpoint`] reads any.
    pub fn read(path: &Path) -> Result<Checkpoint, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let (ck, base) = Resume::open(path).map_err(at)?;
        match base {
            None => ck.read().map_err(at),
            Some(_) => Err(at(format!("{TRAINED_ONLY}, so it needs its program"))),
        }
    }
}

/// What a checkpoint that leaves out frozen params is.
const TRAINED_ONLY: &str = "this checkpoint has only what a run trained";

/// What to do with a checkpoint of another program.
const ITS_PROGRAM: &str = "Use the program that trained it, with the same model, LoRA rank and \
                           optimizer";

/// A checkpoint to resume, as [`Trainer::open_checkpoint`] gives it. Its
/// values stay in their files until a run takes them.
pub struct Resume {
    /// The number of steps trained.
    pub step: u64,
    vocab: Option<Vocab>,
    pub params: Params,
    states: Params,
    /// The scale of the gradients that the run got to, if it is not the first.
    scale: Option<f32>,
}

impl From<Checkpoint> for Resume {
    fn from(ck: Checkpoint) -> Resume {
        Resume {
            step: ck.step,
            vocab: ck.vocab,
            params: ck.params.into(),
            states: ck.states.into(),
            scale: None,
        }
    }
}

impl Resume {
    /// The checkpoint with its values in memory.
    pub fn read(self) -> Result<Checkpoint, String> {
        Ok(Checkpoint {
            step: self.step,
            vocab: self.vocab,
            params: self.params.read()?,
            states: self.states.read()?,
        })
    }

    /// The checkpoint in the file at `path` and what it leaves out.
    fn open(path: &Path) -> Result<(Resume, Option<Base>), String> {
        let io = |e: std::io::Error| io_message(&e);
        let mut file = std::fs::File::open(path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();
        let mut start = Vec::new();
        (&mut file).take(9).read_to_end(&mut start).map_err(io)?;
        if start.starts_with(C_MAGIC) {
            return Err(C_SAVE.into());
        }
        if is_safetensors(&start) {
            if SafeTensors::new(file, len)?.meta(BASE_KEY).is_some() {
                return Err("this file has only the params that a run trained and no \
                            optimizer state, so no run can resume from it. To resume a \
                            run later, save it to a name that does not end in \
                            .safetensors, such as tuned.ck. To train on from this one, \
                            write the whole model with `frugl export` and start from that"
                    .into());
            }
            return Err("this safetensors file has params but no optimizer state: \
                        start a run from it with `model M from \"FILE\"`"
                .into());
        }
        if is_index(&start) {
            return Err(
                "this safetensors index names params but no optimizer state: \
                        start a run from it with `model M from \"FILE\"`"
                    .into(),
            );
        }
        const NOT: &str = "not a frugl checkpoint";
        if !MAGIC.as_bytes().starts_with(&start) {
            return Err(NOT.into());
        }
        file.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut file = BufReader::new(file);
        let mut header = String::new();
        while !header.ends_with("\nend\n") {
            match file.read_line(&mut header) {
                Ok(0) | Err(_) => return Err(NOT.into()),
                Ok(_) if !header.starts_with(MAGIC) => return Err(NOT.into()),
                Ok(_) => {}
            }
        }
        let mut lines = header.lines();
        if lines.next() != Some(MAGIC) {
            return Err(NOT.into());
        }
        let num = |s: &str| s.parse::<u64>().map_err(|_| format!("bad number `{s}`"));
        let shape = |dims: &[&str]| {
            let dims = dims.iter().map(|d| num(d).map(|d| d as usize));
            dims.collect::<Result<Vec<_>, _>>()
        };
        let damaged = |what: &str| {
            format!("the checkpoint is damaged, it has {what}. Use another copy of the file")
        };
        let (mut step, mut vocab, mut hash, mut scale) = (None, None, None, None);
        let (mut frozen, mut params, mut states) = (Vec::new(), Vec::new(), Vec::new());
        let mut at = header.len() as u64;
        for line in lines.take_while(|&l| l != "end") {
            let words: Vec<&str> = line.split(' ').collect();
            match words[..] {
                ["step", n] => step = Some(num(n)?),
                ["scale", n] => {
                    let n = Some(num(n)?).filter(|n| n.is_power_of_two() && *n <= FIRST_SCALE);
                    let bad = || damaged(&format!("the line `{line}` in its header"));
                    scale = Some(n.ok_or_else(bad)? as f32);
                }
                ["vocab", n, ref chars @ ..] => {
                    if num(n)? != chars.len() as u64 {
                        return Err("the vocabulary has the wrong length".into());
                    }
                    let chars = chars
                        .iter()
                        .map(|c| {
                            (u32::try_from(num(c)?).ok())
                                .and_then(char::from_u32)
                                .ok_or_else(|| format!("bad character {c}"))
                        })
                        .collect::<Result<_, _>>()?;
                    vocab = Some(Vocab { chars });
                }
                ["base", h] => hash = Some(h.to_string()),
                ["frozen", name, stored, ref dims @ ..] => {
                    let shape = shape(dims)?;
                    let blocks = |d: DType| shape.last().is_some_and(|n| n % d.block() == 0);
                    let stored = stored.split(',').map(|d| {
                        DType::from_name(d)
                            .filter(|d| d.is_float() || d.is_quantized() && blocks(*d))
                            .ok_or_else(|| damaged(&format!("the line `{line}` in its header")))
                    });
                    frozen.push(Frozen {
                        name: name.to_string(),
                        stored: stored.collect::<Result<_, _>>()?,
                        shape,
                    });
                }
                [kind @ ("param" | "state"), name, "f32", ref dims @ ..] => {
                    let t = TensorInfo::f32(name, shape(dims)?, &mut at)
                        .filter(|_| at <= len)
                        .ok_or("the file ends early")?;
                    let p = FileParam {
                        name: name.to_string(),
                        shape: t.shape.clone(),
                        tensors: vec![t],
                    };
                    match kind {
                        "param" => params.push(p),
                        _ => states.push(p),
                    }
                }
                _ => return Err(format!("bad header line `{line}`")),
            }
        }
        if at < len {
            return Err(format!("{} bytes after the last tensor", len - at));
        }
        if hash.is_none() && !frozen.is_empty() {
            return Err(damaged("`frozen` lines and no `base` line in its header"));
        }
        let step = step.ok_or_else(|| damaged("no `step` line in its header"))?;
        let file = file.into_inner();
        let again = file.try_clone().map_err(io)?;
        let ck = Resume {
            step,
            vocab,
            params: Params::in_file(SafeTensors::raw(file), params)?,
            states: Params::in_file(SafeTensors::raw(again), states)?,
            scale,
        };
        Ok((
            ck,
            hash.map(|h| Base {
                hash: Arc::new(OnceLock::from(h)),
                frozen,
            }),
        ))
    }
}

/// Takes the next values of a tensor that [`write_parts`] writes.
pub(crate) type PieceOut<'a> = dyn FnMut(&[f32]) -> Result<(), String> + 'a;

/// Writes a checkpoint after `step` steps of the tensors `heads`, each
/// `(param, name, shape)`. `values(i, out)` passes the values of tensor `i`
/// to `out`, in order and in as many pieces as it likes. Writing holds no
/// more than the piece it is given. `base` has the params left out. `scale` is
/// the scale of the gradients that the run got to. The file has it only if it is
/// not the first, so that a frugl without scales reads the files of other runs.
pub(crate) fn write_parts(
    path: &Path,
    step: u64,
    vocab: &Option<Vocab>,
    base: Option<&Base>,
    scale: Option<f32>,
    heads: &[(bool, &str, &[usize])],
    values: impl FnMut(usize, &mut PieceOut) -> Result<(), String>,
) -> Result<(), String> {
    let mut out = format!("{MAGIC}\nstep {step}\n");
    if let Some(s) = scale.filter(|&s| s < FIRST_SCALE as f32) {
        out += &format!("scale {s}\n");
    }
    if let Some(v) = vocab {
        out += &format!("vocab {}", v.len());
        for c in &v.chars {
            out += &format!(" {}", *c as u32);
        }
        out.push('\n');
    }
    let mut line = |what: String, shape: &[usize]| {
        out += &what;
        for d in shape {
            out += &format!(" {d}");
        }
        out.push('\n');
    };
    if let Some(b) = base {
        line(format!("base {}", b.hash()), &[]);
        for f in &b.frozen {
            let stored: Vec<&str> = f.stored.iter().map(|d| d.name()).collect();
            line(format!("frozen {} {}", f.name, stored.join(",")), &f.shape);
        }
    }
    for &(param, name, shape) in heads {
        let kind = if param { "param" } else { "state" };
        line(format!("{kind} {name} f32"), shape);
    }
    out += "end\n";
    let io = |e: std::io::Error| format!("{}: {}", path.display(), io_message(&e));
    write_file(path, |file| {
        file.write_all(out.as_bytes()).map_err(io)?;
        let tensors = heads.iter().map(|&(_, name, shape)| (name, shape));
        write_values(file, path, tensors, values)
    })
}

/// Writes the values of `tensors`, given by name and shape, to `file`, which
/// becomes the file `path`. `values` passes them as for [`write_parts`].
pub(crate) fn write_values<'a>(
    file: &mut impl Write,
    path: &Path,
    tensors: impl Iterator<Item = (&'a str, &'a [usize])>,
    mut values: impl FnMut(usize, &mut PieceOut) -> Result<(), String>,
) -> Result<(), String> {
    let io = |e: std::io::Error| format!("{}: {}", path.display(), io_message(&e));
    for (i, (name, shape)) in tensors.enumerate() {
        let mut n = 0;
        values(i, &mut |piece| {
            n += piece.len();
            // The NaN of an invalid operation has another sign on ARM than on x86.
            let one = |v: &f32| if v.is_nan() { f32::NAN } else { *v };
            (piece.iter()).try_for_each(|v| file.write_all(&one(v).to_le_bytes()).map_err(io))
        })?;
        if n != shape.iter().product::<usize>() {
            return Err(format!("internal error: `{name}` has {n} values"));
        }
    }
    Ok(())
}

/// What to write if the state `name`, which only one of a program and its
/// checkpoint has, is the rest of a param in bf16. `who` stored it so.
fn other_storage(name: &str, who: &str) -> String {
    match name.ends_with(".rest") {
        true => format!(
            ": {who} its params with `store bf16 for params;`. Write that line in both programs or \
             in none"
        ),
        false => String::new(),
    }
}

impl Trainer {
    /// The bytes of the tensors in a checkpoint that `saves` says, or only of
    /// what trains and its optimizer state. The header comes on top.
    pub fn checkpoint_bytes(&self, saves: Option<&Saves>) -> Result<u64, String> {
        let g = &self.step;
        let trained: Vec<&str> = (crate::save::trained(g))
            .map(|p| &*g.params[p as usize].name)
            .collect();
        let held = |p: &&Part| match saves {
            _ if !p.param => true,
            None => trained.contains(&&*p.name),
            Some(Saves::On(base)) => !base.has(&p.name),
            Some(_) => true,
        };
        let size = |p: &Part| 4 * p.shape.iter().map(|&d| d as u64).product::<u64>();
        Ok(self.checkpoint_parts()?.iter().filter(held).map(size).sum())
    }

    /// The tensors of a checkpoint of the training step, in file order:
    /// the root params, then each state but those that hold nothing between steps.
    /// An int8 state is saved as one f32 tensor of the values it holds.
    pub(crate) fn checkpoint_parts(&self) -> Result<Vec<Part>, String> {
        let g = &self.step;
        let mut parts = Vec::new();
        for (i, (p, ty, _)) in persistents(g).enumerate() {
            let (param, name) = match p {
                Persistent::Param(k) => (true, &g.params[k as usize].name),
                Persistent::State(k) => (false, &g.states[k as usize].name),
            };
            let state = match p {
                Persistent::State(k) => Some(k),
                Persistent::Param(_) => None,
            };
            if state.is_some_and(|k| unsaved(&g.states[k as usize]))
                || self.stored.iter().any(|q| Some(q.scales) == state)
            {
                continue;
            }
            let base = i - state.unwrap_or(0) as usize;
            match self.stored.iter().position(|q| Some(q.codes) == state) {
                Some(k) => {
                    let q = &self.stored[k];
                    parts.push(Part {
                        param,
                        name: q.name.clone(),
                        shape: q.shape.clone(),
                        source: Source::Int8 {
                            k,
                            codes: i,
                            scales: base + q.scales as usize,
                        },
                    });
                }
                // A param stored in bf16, f16, q8 or q4 and the rest of one in
                // f16 are saved as the f32 values they widen to exactly.
                None if !matches!(ty.dtype, DType::F32 | DType::BF16 | DType::F16)
                    && !(param && ty.dtype.is_quantized()) =>
                {
                    return Err(format!(
                        "`{name}` is {}, checkpoints hold only f32",
                        ty.dtype
                    ));
                }
                None => parts.push(Part {
                    param,
                    name: name.clone(),
                    shape: ty.shape.clone(),
                    source: Source::Tensor(i),
                }),
            }
        }
        Ok(parts)
    }

    /// The checkpoint of a training step environment after `step` steps.
    /// Optimizer state stored in int8 is saved as the f32 values it holds.
    /// An f32 environment's values move into the checkpoint without a copy.
    pub fn checkpoint<F: Float>(&self, env: Env<F>, step: u64) -> Result<Checkpoint, String> {
        let mut left: Vec<Option<Tensor<F>>> = (env.params.into_iter().flatten())
            .chain(env.states)
            .map(Some)
            .collect();
        let mut take = |i: usize| left[i].take().expect("each tensor is saved once").data;
        let f32s = |v: Vec<F>| v.into_iter().map(|v| v.to_f64() as f32).collect::<Vec<_>>();
        let (mut params, mut states) = (Vec::new(), Vec::new());
        for part in self.checkpoint_parts()? {
            let data = match part.source {
                Source::Tensor(i) => f32s(take(i)),
                Source::Int8 { k, codes, scales } => {
                    let codes: Vec<i8> = take(codes).iter().map(|v| v.to_f64() as i8).collect();
                    self.stored[k].dequantize(&codes, &f32s(take(scales)))
                }
            };
            let list = if part.param { &mut params } else { &mut states };
            list.push(Saved {
                name: part.name,
                shape: part.shape,
                data: SavedData::F32(data),
            });
        }
        Ok(Checkpoint {
            step,
            vocab: self.vocab.clone(),
            params,
            states,
        })
    }

    /// Fails unless a checkpoint of a model trained on the data of `vocab`
    /// fits this program's data.
    fn same_data(&self, vocab: &Option<Vocab>) -> Result<(), String> {
        if self.any_text || *vocab == self.vocab {
            return Ok(());
        }
        let data = |v: &Option<Vocab>, other: &str| {
            v.as_ref().map_or(other.into(), |v| {
                format!("text of {} distinct characters", v.len())
            })
        };
        let own = match self.columns.is_empty() {
            true => "token files",
            false => "columns",
        };
        Err(format!(
            "the checkpoint was trained on {}, the data is {}: \
             train and sample on the same data",
            data(vocab, "token files or columns"),
            data(&self.vocab, own)
        ))
    }

    /// The training step environment with the params and optimizer state of
    /// `ck`. Every root param and state of the program must be in `ck` with
    /// the same shape. `ck` must hold nothing else.
    pub fn restore<F: Float>(&self, ck: Checkpoint) -> Result<Env<F>, String> {
        self.start_env_of(self.resume_start(ck.into())?)
    }

    /// The params and optimizer state of `ck` as the start of a run, as for
    /// [`Trainer::restore`].
    pub(crate) fn resume_start(&self, ck: Resume) -> Result<Start, String> {
        self.same_data(&ck.vocab)?;
        Ok(Start {
            states: Some(ck.states),
            seed: None,
            scale: ck.scale,
            ..Start::from(ck.params, 0, self.stored.len())
        })
    }

    /// The value that the run of `start` gives the root param or state
    /// `p` of the training step, of type `ty` and initialized by `init`:
    /// the saved tensor of the same name, or without saved optimizer state,
    /// the state's initial value. A run from given params starts a param
    /// they do not hold from its init. State that the step stores in int8 is
    /// stored from its f32 values. Call it for each tensor in the order of
    /// [`frugl_interp::persistents`], then [`Trainer::finish_start`]. It
    /// takes the saved values, so their memory goes back as they are used.
    pub(crate) fn start_value<F: Float>(
        &self,
        start: &mut Start,
        p: Persistent,
        ty: &TensorType,
        init: &Init,
    ) -> Result<Tensor<F>, String> {
        let g = &self.step;
        // The int8 state whose codes or scales this is.
        let stored =
            match p {
                Persistent::State(i) => self.stored.iter().enumerate().find_map(|(k, q)| {
                    (q.codes == i || q.scales == i).then_some((k, q.scales == i))
                }),
                Persistent::Param(_) => None,
            };
        let values = match (p, &mut start.states) {
            (Persistent::Param(i), _) => {
                let name = &g.params[i as usize].name;
                let Some(x) = start.params.take("param", name, &ty.shape)? else {
                    return match start.seed {
                        Some(_) if drawn_ternary(ty, init) => Err(not_ternary(name)),
                        Some(seed) => Ok(init_tensor(ty, init, param_seed(seed, name))),
                        None => Err(format!("the checkpoint has no param `{name}`")),
                    };
                };
                start.params_used += 1;
                x.into_data()?
            }
            (Persistent::State(i), states) => {
                let name = &g.states[i as usize].name;
                let Some(saved) = states.as_mut().filter(|_| !unsaved(&g.states[i as usize]))
                else {
                    // A file of weights may hold a `state` of the program too, as
                    // the running means of a batch norm.
                    let held = is_own(name) || self.is_copy(i);
                    start.params_used += usize::from(held && start.params.shape(name).is_some());
                    let own = match held {
                        true => start.params.take_state(name, &ty.shape)?,
                        false => None,
                    };
                    let Some(x) = own else {
                        // As a param that the file does not hold.
                        let seed = param_seed(start.seed.unwrap_or(0), name);
                        return Ok(init_tensor(ty, init, seed));
                    };
                    let x = x.into_data()?.into_f32();
                    let x = x.into_iter().map(|x| F::from_f64(x as f64)).collect();
                    return Ok(Tensor::new(ty.shape.clone(), round_values(ty.dtype, x)));
                };
                if let Some((k, true)) = stored {
                    let s = start.scales[k].take().expect("codes come before scales");
                    return Ok(Tensor::new(ty.shape.clone(), floats(s)));
                }
                let (name, shape) = match stored {
                    Some((k, _)) => (&self.stored[k].name, &self.stored[k].shape),
                    None => (name, &ty.shape),
                };
                (saved.take("state", name, shape)?)
                    .ok_or_else(|| format!("the checkpoint has no state `{name}`"))?
                    .into_data()?
            }
        };
        let values = values.into_f32();
        let data = match stored {
            Some((k, _)) => {
                let (codes, scales) = self.stored[k].quantize(&values);
                start.scales[k] = Some(scales);
                codes.iter().map(|&c| F::from_f64(c as f64)).collect()
            }
            // A param stored in bf16 takes each value rounded to nearest
            // even, and one stored in q8 or q4 the values its codes give,
            // as the compiled step stores them. Ternary rounds nothing.
            None => {
                let x: Vec<F> = values.into_iter().map(|x| F::from_f64(x as f64)).collect();
                match (ty.dtype, p) {
                    (DType::Ternary, Persistent::Param(i)) => {
                        let stored = round_values(ty.dtype, x.clone());
                        if stored != x {
                            return Err(not_ternary(&g.params[i as usize].name));
                        }
                        stored
                    }
                    _ => round_values(ty.dtype, x),
                }
            }
        };
        Ok(Tensor::new(ty.shape.clone(), data))
    }

    /// Stores the value of root param `i` of type `ty` and init `init`, as
    /// [`Trainer::start_value`] gives it in f32, in `to`. A bf16 value then
    /// reaches a param stored in bf16 without a copy in f32, and a param still
    /// in its file is read a part at a time. Call it in the same order.
    pub(crate) fn start_param(
        &self,
        start: &mut Start,
        i: u32,
        ty: &TensorType,
        init: &Init,
        to: &mut impl Store,
    ) -> Result<(), String> {
        let name = &self.step.params[i as usize].name;
        let Some(x) = start.params.take("param", name, &ty.shape)? else {
            return match start.seed {
                Some(seed) => {
                    to.put(Piece::F32(
                        &init_tensor::<f32>(ty, init, param_seed(seed, name)).data,
                    ));
                    Ok(())
                }
                None => Err(format!("the checkpoint has no param `{name}`")),
            };
        };
        start.params_used += 1;
        x.store(to)
    }

    /// Fails if `start` holds params or state that the program does not,
    /// after [`Trainer::start_value`] gave every tensor.
    pub(crate) fn finish_start(&self, start: &Start) -> Result<(), String> {
        if start.params.len() != start.params_used {
            let params = self.step.params.iter().map(|p| &p.name);
            let own: Vec<_> = (params.chain(self.step.states.iter().map(|s| &s.name))).collect();
            let mut more = start.params.names();
            more.retain(|n| !own.iter().any(|o| o == n));
            return Err(match more.first() {
                Some(name) => format!(
                    "the checkpoint has `{name}`, which is no param of the program{}",
                    match more.len() {
                        1 => String::new(),
                        n => format!(", and {} more such tensors", n - 1),
                    }
                ),
                None => "the checkpoint has params the program does not".into(),
            });
        }
        let unsaved = self.step.states.iter().filter(|s| unsaved(s));
        if let Some(states) = &start.states
            && states.len() != self.step.states.len() - self.stored.len() - unsaved.count()
        {
            return Err("the checkpoint has params or state the program does not".into());
        }
        Ok(())
    }

    /// The training step environment that a run of `start` starts from.
    pub(crate) fn start_env_of<F: Float>(&self, mut start: Start) -> Result<Env<F>, String> {
        check_env::<F>(&self.step).map_err(|e| e.0)?;
        let env = Env::<F>::try_from_fn(&self.step, |p, ty, init| {
            self.start_value(&mut start, p, ty, init)
        })?;
        self.finish_start(&start)?;
        Ok(env)
    }

    /// Reads the params that a `model ... from "file"` clause names: a
    /// frugl checkpoint, an llm.c GPT-2 model file, a safetensors file or a
    /// safetensors index. The params of an llm.c file or a Hugging Face GPT-2 file take the
    /// names of the program's params.
    pub fn load_from(&self, path: &Path) -> Result<Vec<Saved>, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        self.open_from(path)?.read().map_err(at)
    }

    /// The params of the file `path`, as [`Trainer::load_from`] reads
    /// them, but those of a safetensors file stay in the file until they
    /// are used. The params that a learned file leaves out come from the
    /// file that the program's model starts from.
    pub fn open_from(&self, path: &Path) -> Result<Params, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let mut file = std::fs::File::open(path).map_err(|e| at(io_message(&e)))?;
        let mut head = Vec::new();
        (&mut file)
            .take(9)
            .read_to_end(&mut head)
            .map_err(|e| at(io_message(&e)))?;
        if head.starts_with(&LLMC_MAGIC.to_le_bytes()) {
            let len = file.metadata().map_err(|e| at(io_message(&e)))?.len();
            std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(4))
                .map_err(|e| at(io_message(&e)))?;
            return self.read_llmc(&mut file, len).map(Params::from).map_err(at);
        }
        if is_safetensors(&head) {
            let len = file.metadata().map_err(|e| at(io_message(&e)))?.len();
            let st = SafeTensors::new(file, len).map_err(at)?;
            if let Some(hash) = st.meta(BASE_KEY).map(String::from) {
                return self.open_learned(st, path, &hash);
            }
            if is_peft(&st) && !self.tensors.is_empty() {
                return self.open_adapter(st, path);
            }
            return self.read_safetensors(st).map_err(at);
        }
        if is_index(&head) {
            let files = self.files.as_ref();
            let st = SafeTensors::open_later(path, files.map(|f| &**f)).map_err(at)?;
            let files = files.filter(|_| !st.later.is_empty()).cloned();
            let mut params = self.read_safetensors(st).map_err(at)?;
            params.files = files;
            return Ok(params);
        }
        if head.starts_with(&C_MAGIC[..4]) {
            return Err(at(C_SAVE.into()));
        }
        if head.len() < 4 || !MAGIC.as_bytes().starts_with(&head) {
            return Err(at(
                "not a frugl checkpoint, an llm.c GPT-2 model file or a safetensors file".into(),
            ));
        }
        let ck = self.open_params(path)?;
        let (mut params, mut states) = (ck.params, ck.states);
        states.retain(|name| {
            let at = self.step.states.iter().position(|s| s.name == name);
            at.is_some_and(|i| is_own(name) || self.is_copy(i as u32))
        });
        params.states = Some(Box::new(states));
        Ok(params)
    }

    /// The checkpoint at `path`, for a run that goes on where the one that
    /// saved it ended. The frozen params that the file leaves out come from
    /// the file that the program's model starts from.
    pub fn open_checkpoint(&self, path: &Path) -> Result<Resume, String> {
        let mut ck = self.open_params(path)?;
        (self.fits(&ck)).map_err(|e| format!("{}: {e}. {ITS_PROGRAM}", path.display()))?;
        ck.params.frozen.get_or_insert_default();
        Ok(ck)
    }

    /// Writes to the learned file `out` what the run that saved the checkpoint
    /// `state` had learned by then, as that run writes it.
    pub fn write_learned_of(&self, state: &Path, out: &Path) -> Result<(), String> {
        let (ck, _) = Resume::open(state).map_err(|e| format!("{}: {e}", state.display()))?;
        let mut from = self.base.as_ref().map(|b| self.open_from(b)).transpose()?;
        let learned = self.learned(out, from.as_mut())?;
        self.write_learned(&ck.params.read()?, &learned, out, ck.step)
    }

    /// The checkpoint at `path`, whose optimizer state may be another
    /// program's.
    fn open_params(&self, path: &Path) -> Result<Resume, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let (mut ck, base) = Resume::open(path).map_err(at)?;
        self.same_data(&ck.vocab).map_err(at)?;
        if let Some(base) = base {
            let file = self.base_file(path, TRAINED_ONLY)?;
            let frozen = base.frozen.iter().map(|f| (&f.name[..], &f.shape[..]));
            for (name, shape) in frozen.chain(ck.params.held.iter().flat_map(Held::shapes)) {
                let p = self.fwd.params.iter().find(|p| p.name == name);
                (p.ok_or_else(|| format!("the program has no param `{name}` of the checkpoint")))
                    .and_then(|p| check_shape("param", name, shape, &p.ty.shape))
                    .map_err(|e| at(format!("{e}. {ITS_PROGRAM}")))?;
            }
            let rest = self.open_rest(file, path, TRAINED_ONLY, &base.hash, |p| !base.has(p))?;
            ck.params.append(rest);
            ck.params.frozen = Some(base.frozen);
        }
        Ok(ck)
    }

    /// Fails unless `ck` holds just what a checkpoint of this program does.
    fn fits(&self, ck: &Resume) -> Result<(), String> {
        let parts = self.checkpoint_parts()?;
        for (kind, param, held) in [("param", true, &ck.params), ("state", false, &ck.states)] {
            let mine = || parts.iter().filter(move |p| p.param == param);
            for p in mine() {
                let shape = (held.shape(&p.name)).ok_or_else(|| {
                    let why = other_storage(&p.name, "this program stores");
                    format!("the checkpoint has no {kind} `{}`{why}", p.name)
                })?;
                check_shape(kind, &p.name, shape, &p.shape)?;
            }
            if let Some(name) = (held.names().iter()).find(|n| !mine().any(|p| p.name == **n)) {
                let why = other_storage(name, "the program of the checkpoint stored");
                return Err(format!(
                    "the checkpoint has the {kind} `{name}`, which the program does not{why}"
                ));
            }
        }
        Ok(())
    }

    /// The shapes of GPT-2's 16 tensors in llm.c's order, for the dims
    /// `[maxT, L, C, Vp]`, after checking that the program's root params
    /// have them. `who` names the layout in errors.
    fn check_gpt2(&self, dims: [usize; 4], who: &str) -> Result<[Vec<usize>; 16], String> {
        let [max_t, l, c, vp] = dims;
        let shapes: [Vec<usize>; 16] = [
            vec![vp, c],
            vec![max_t, c],
            vec![l, c],
            vec![l, c],
            vec![l, 3 * c, c],
            vec![l, 3 * c],
            vec![l, c, c],
            vec![l, c],
            vec![l, c],
            vec![l, c],
            vec![l, 4 * c, c],
            vec![l, 4 * c],
            vec![l, c, 4 * c],
            vec![l, c],
            vec![c],
            vec![c],
        ];
        let params = &self.fwd.params;
        if params.len() != shapes.len() {
            return Err(format!(
                "the program has {} params, a GPT-2 model of {who} has {}",
                params.len(),
                shapes.len()
            ));
        }
        for ((p, shape), name) in params.iter().zip(&shapes).zip(LLMC_NAMES) {
            let want = TensorType::new(DType::F32, shape.clone());
            if p.ty != want {
                return Err(format!(
                    "{who}'s `{name}` is {want} for maxT {max_t}, L {l}, C {c} and Vp {vp}, \
                     the program's param `{}` is {}",
                    p.name, p.ty
                ));
            }
        }
        Ok(shapes)
    }

    /// Reads the params of an llm.c GPT-2 model file of `len` bytes from
    /// `file`, positioned after the magic number.
    fn read_llmc(&self, file: &mut std::fs::File, len: u64) -> Result<Vec<Saved>, String> {
        let io = |e: std::io::Error| io_message(&e);
        let mut head = [0; LLMC_HEADER - 4];
        file.read_exact(&mut head).map_err(io)?;
        let word = |i: usize| i32::from_le_bytes(head[4 * (i - 1)..][..4].try_into().unwrap());
        let elem = match word(1) {
            3 => 4,
            5 => 2,
            v => {
                return Err(format!(
                    "llm.c model file version {v}, frugl reads versions 3 (f32) and 5 (bf16)"
                ));
            }
        };
        let mut dims = [0; 6];
        for (i, d) in dims.iter_mut().enumerate() {
            *d = usize::try_from(word(i + 2))
                .ok()
                .filter(|&d| d > 0)
                .ok_or("bad llm.c model header")?;
        }
        let [max_t, _, l, _, c, vp] = dims;
        self.same_data(&None)?;
        let shapes = self.check_gpt2([max_t, l, c, vp], "llm.c")?;
        let params = &self.fwd.params;
        let values: usize = shapes.iter().map(|s| s.iter().product::<usize>()).sum();
        let want = (LLMC_HEADER + values * elem) as u64;
        if len != want {
            return Err(format!(
                "the header gives {values} values, {want} bytes with the header, \
                 but the file has {len} bytes"
            ));
        }
        let mut buf = vec![0; crate::READ];
        let mut out = Vec::with_capacity(params.len());
        for (p, shape) in params.iter().zip(shapes) {
            let n = shape.iter().product::<usize>();
            let mut data = match elem {
                4 => SavedData::F32(Vec::with_capacity(n)),
                _ => SavedData::Bf16(Vec::with_capacity(n)),
            };
            while data.len() < n {
                let k = ((n - data.len()) * elem).min(buf.len());
                file.read_exact(&mut buf[..k]).map_err(io)?;
                match &mut data {
                    SavedData::F32(d) => d.extend(
                        buf[..k]
                            .as_chunks()
                            .0
                            .iter()
                            .map(|&b| f32::from_le_bytes(b)),
                    ),
                    SavedData::Bf16(d) => d.extend(
                        buf[..k]
                            .as_chunks()
                            .0
                            .iter()
                            .map(|&b| u16::from_le_bytes(b)),
                    ),
                }
            }
            out.push(Saved {
                name: p.name.clone(),
                shape,
                data,
            });
        }
        Ok(out)
    }

    /// The GPT-2 dims `[maxT, L, C, Vp]` of the program's root params, or
    /// why they are not GPT-2's in llm.c's order with at most Vp classes.
    fn gpt2_dims(&self, who: &str) -> Result<[usize; 4], String> {
        let shape = |i: usize| self.fwd.params.get(i).map(|p| &p.ty.shape[..]);
        let dims = match (shape(0), shape(1), shape(2)) {
            (Some(&[vp, c]), Some(&[max_t, _]), Some(&[l, _])) => [max_t, l, c, vp],
            _ => {
                return Err(format!(
                    "the program's params are not GPT-2's in the order of {who}"
                ));
            }
        };
        self.check_gpt2(dims, who)?;
        if self.classes > dims[3] {
            return Err(format!(
                "the loss has {} classes, more than the {} rows of `wte`",
                self.classes, dims[3]
            ));
        }
        Ok(dims)
    }

    /// The params of a safetensors file: a Hugging Face GPT-2 model, read
    /// now, if it has `wte.weight`, or else tensors with the names that the
    /// program's params give with `from`, or else tensors named as the
    /// program's params.
    fn read_safetensors(&self, mut st: SafeTensors<std::fs::File>) -> Result<Params, String> {
        // Another model may name a tensor of its own like that, and so may
        // GPT-2 in a file without the names of GPT-2's layers.
        let own = self.own_tensors();
        let names = own.iter().flat_map(|t| t.0.iter().cloned()).collect();
        crate::hf::full_names(&mut st.tensors, &names);
        let own = |name: &String| names.contains(name);
        let gpt2 = self.gpt2_dims("Hugging Face").is_ok();
        for prefix in ["", "transformer."] {
            let wte = format!("{prefix}wte.weight");
            let layers = st.get(&format!("{prefix}h.0.ln_1.weight")).is_some();
            if st.get(&wte).is_some() && (gpt2 && layers || !own(&wte)) {
                return self.read_hf_gpt2(&mut st, prefix).map(Params::from);
            }
        }
        self.check_vocab(&st)?;
        let mut multimodal = false;
        let params = if self.tensors.is_empty() {
            (st.tensors.iter())
                .map(|t| FileParam {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    tensors: vec![t.clone()],
                })
                .collect()
        } else {
            let whole = self.names_multimodal();
            if !whole {
                multimodal = crate::hf::keep_text(&mut st.tensors);
            }
            let tensors = self.own_tensors();
            let names: std::collections::HashSet<String> =
                tensors.iter().flat_map(|t| t.0.iter().cloned()).collect();
            if whole {
                (st.tensors).retain(|t| names.contains(&t.name) || !other_part(&t.name));
            }
            (st.tensors).retain(|t| {
                !crate::hf::unread_key(&t.name, &names)
                    && (names.contains(&t.name) || !crate::hf::left_out(&t.name, &names))
                    && !(grams::reads(&self.fwd) && grams::in_table(&t.name))
            });
            self.named_params(&mut st, &tensors)?
        };
        Ok(Params {
            multimodal,
            ..Params::in_file(st, params)?
        })
    }

    /// Whether the program itself names the tensors of a multimodal model.
    pub(crate) fn names_multimodal(&self) -> bool {
        let whole = ["language_model.", "model.llm."];
        (self.tensors.iter()).any(|(_, from)| whole.iter().any(|w| from.contains(w)))
    }

    /// Fails unless the model of `st` was trained on this program's data.
    pub(crate) fn check_vocab<R>(&self, st: &SafeTensors<R>) -> Result<(), String>
    where
        R: Read + std::io::Seek,
    {
        self.same_data(&st.meta(VOCAB_KEY).map(parse_vocab).transpose()?)
    }

    /// The value of the metadata `frugl.vocab`, if the model was trained on
    /// text.
    pub(crate) fn vocab_meta(&self) -> Option<String> {
        self.vocab.as_ref().map(|v| {
            let codes: Vec<String> = v.chars.iter().map(|&c| (c as u32).to_string()).collect();
            codes.join(" ")
        })
    }

    /// The program's root params that `params` does not hold, in
    /// declaration order. A run from `params` starts them from their init.
    pub fn missing_params(&self, params: &Params) -> Vec<String> {
        let names = params.names();
        (self.fwd.params.iter())
            .filter(|p| !names.contains(&p.name.as_str()))
            .map(|p| p.name.clone())
            .collect()
    }

    /// How many other tokens have the same row as `token` in the frozen
    /// matrix that gives the logits of a Hugging Face model, `lm_head` or
    /// the embedding it is tied to. Such tokens get the same logits whatever
    /// else trains. It is 0 for params that are not in a safetensors file.
    pub fn same_logits(&self, params: &mut Params, token: u32) -> Result<usize, String> {
        let head = ["lm_head.weight", "embed_tokens.weight"]
            .iter()
            .find_map(|end| self.tensors.iter().find(|(_, from)| from.ends_with(end)));
        let Some((name, _)) = head.filter(|(name, _)| self.frozen.contains(name)) else {
            return Ok(0);
        };
        for held in &mut params.held {
            let Held::File(st, file) = held else { continue };
            if !st.later.is_empty() {
                continue;
            }
            let Some(p) = file.iter().find(|p| p.name == *name) else {
                continue;
            };
            let ([rows, n], [t]) = (&p.shape[..], &p.tensors[..]) else {
                continue;
            };
            let (n, token) = (*n, token as usize);
            let mut row = |k: usize, n_read: usize| st.read_range(t, k * n..k * n + n_read);
            let mine = row(token, n)?;
            let mut same = 0;
            for k in (0..*rows).filter(|&k| k != token) {
                // The first values tell most rows apart.
                let few = n.min(16);
                if row(k, few)? == mine[..few] && row(k, n)? == mine {
                    same += 1;
                }
            }
            return Ok(same);
        }
        Ok(0)
    }

    /// The names and shape of the tensors that hold root param `p` in a
    /// model file, in the order of the param's values: the name its `from`
    /// gives (see [`frugl_front::tensor_names`]), or else the param's own
    /// name.
    pub(crate) fn file_tensors(&self, p: &ParamInfo) -> (Vec<String>, Vec<usize>) {
        file_tensors(&self.tensors, p)
    }

    /// [`Trainer::file_tensors`] of each root param.
    pub(crate) fn own_tensors(&self) -> Vec<(Vec<String>, Vec<usize>)> {
        let params = self.fwd.params.iter();
        params.map(|p| self.file_tensors(p)).collect()
    }

    /// Makes two tensors of each that a param and its low values are, as `store
    /// k4 for frozen` keeps them (see [`quantized::low`]).
    fn split_lows<R: Read + std::io::Seek>(
        &self,
        st: &mut SafeTensors<R>,
        tensors: &[(Vec<String>, Vec<usize>)],
    ) {
        for (_, (names, _)) in (self.fwd.params.iter().zip(tensors)).filter(|(p, _)| is_low(p)) {
            for low in names {
                let name = low.strip_suffix(LOW).unwrap_or(low);
                if let Some(t) = st.tensors.iter_mut().find(|t| t.name == name) {
                    let (codes, low) = quantized::split(t);
                    *t = codes;
                    st.tensors.push(low);
                }
            }
        }
    }

    /// The param with the low values of param `p`, if it has one.
    fn low_of(&self, p: usize) -> Option<usize> {
        let own = |q: &ParamInfo| q.name.strip_suffix(LOW) == Some(&self.fwd.params[p].name);
        self.fwd.params.iter().position(own)
    }

    /// The values `range` of param `p`, which `read` gives, with the low values
    /// of its blocks.
    fn whole<'a>(
        &self,
        read: &ReadParam<'a>,
        p: usize,
        range: Range<usize>,
        mut data: Cow<'a, [f32]>,
    ) -> std::io::Result<Cow<'a, [f32]>> {
        if let Some(low) = self.low_of(p) {
            let low = read(low, range.start / QBLOCK..range.end / QBLOCK)?;
            for (x, low) in data
                .to_mut()
                .as_chunks_mut::<QBLOCK>()
                .0
                .iter_mut()
                .zip(&*low)
            {
                x.iter_mut().for_each(|x| *x += low);
            }
        }
        Ok(data)
    }

    /// The params of a model file whose tensors have the names that
    /// `tensors` gives each of the program's params, such as those that
    /// `from` gives for a Hugging Face Llama model. The file must hold
    /// every tensor the params name, with the shape given there, and no
    /// other tensor but copies of them, such as the LM head that Qwen3-0.6B
    /// keeps next to the embedding it is tied to. A param none of whose
    /// tensors is in the file is left out, so that the run starts it from
    /// its init. A param with `{}` in its name needs all of its
    /// tensors or none.
    pub(crate) fn named_params<R: Read + std::io::Seek>(
        &self,
        st: &mut SafeTensors<R>,
        tensors: &[(Vec<String>, Vec<usize>)],
    ) -> Result<Vec<FileParam>, String> {
        self.split_lows(st, tensors);
        let mut used = 0;
        let mut out = Vec::with_capacity(self.fwd.params.len());
        for (p, (names, want)) in self.fwd.params.iter().zip(tensors) {
            if let Some(param) = file_param(st, p, names, want)? {
                used += names.len();
                out.push(param);
            }
        }
        for s in self.own_states() {
            if let Some(t) = st.get(&s.name).filter(|t| t.shape == s.ty.shape) {
                used += 1;
                out.push(FileParam {
                    name: s.name.clone(),
                    shape: t.shape.clone(),
                    tensors: vec![t.clone()],
                });
            }
        }
        if used != st.tensors.len() {
            let names: std::collections::HashSet<&str> = (tensors.iter().flat_map(|t| &t.0))
                .map(String::as_str)
                .collect();
            let (named, extra): (Vec<_>, Vec<_>) =
                (st.tensors.clone().into_iter()).partition(|t| names.contains(t.name.as_str()));
            if extra.is_empty() {
                return Err("two params of the program name the same tensor".into());
            }
            for t in &extra {
                let mut copy = false;
                for u in &named {
                    if st.same_bytes(t, u)? {
                        copy = true;
                        break;
                    }
                }
                if !copy {
                    return Err(format!(
                        "no param of the program names the file's `{}`",
                        t.name
                    ));
                }
            }
            if used + extra.len() != st.tensors.len() {
                return Err("two params of the program name the same tensor".into());
            }
        }
        Ok(out)
    }

    /// Reads the params of a Hugging Face GPT-2 model file whose tensor
    /// names start with `prefix`.
    fn read_hf_gpt2<R: Read + std::io::Seek>(
        &self,
        st: &mut SafeTensors<R>,
        prefix: &str,
    ) -> Result<Vec<Saved>, String> {
        let who = "Hugging Face";
        self.same_data(&None)?;
        let [_, l, c, vp] = self.gpt2_dims(who)?;
        let v = self.classes;
        let names = hf_names(l);
        for t in &st.tensors {
            // The head is outside the `transformer.` of GPT2LMHeadModel.
            let name = t.name.strip_prefix(prefix).unwrap_or("");
            let known = t.name == HEAD
                || names.iter().flatten().any(|n| n == name)
                || name.strip_prefix("h.").is_some_and(|n| {
                    let n = n.split_once('.').map_or("", |x| x.1);
                    n == "attn.bias" || n == "attn.masked_bias"
                });
            if !known {
                return Err(format!(
                    "`{}` is not a tensor of a GPT-2 model with L {l}",
                    t.name
                ));
            }
        }
        let mut out = Vec::with_capacity(names.len());
        for (k, p) in self.fwd.params.iter().enumerate() {
            let shape = &p.ty.shape;
            let transposed = HF_GPT2[k].1;
            let mut data = Vec::with_capacity(shape.iter().product());
            for name in &names[k] {
                // The shape in the file: one layer, transposed for a weight.
                let mut want = if layered(k) {
                    shape[1..].to_vec()
                } else {
                    shape.clone()
                };
                if k == 0 {
                    want[0] = v;
                }
                if transposed {
                    want.reverse();
                }
                let full = format!("{prefix}{name}");
                let t = st
                    .get(&full)
                    .ok_or_else(|| format!("the file has no `{full}`"))?
                    .clone();
                if t.shape != want {
                    let hint = if k == 0 {
                        format!(" for a vocabulary of {v}, the classes of the loss")
                    } else {
                        String::new()
                    };
                    return Err(format!(
                        "`{full}` is {:?} in the file, GPT-2 with L {l} and C {c} needs {want:?}{hint}",
                        t.shape
                    ));
                }
                let values = st.read(&t)?;
                if transposed {
                    data.extend(transpose(&values, want[0]));
                } else {
                    data.extend(values);
                }
            }
            if k == 0 {
                // llm.c pads the vocabulary to Vp with rows of zeros.
                data.resize(vp * c, 0.0);
            }
            out.push(Saved {
                name: p.name.clone(),
                shape: shape.clone(),
                data: SavedData::F32(data),
            });
        }
        if let Some(t) = st.get(HEAD).cloned() {
            let tied = t.shape == [v, c] && st.read(&t)? == out[0].data.to_f32()[..v * c];
            if !tied {
                return Err(format!(
                    "`{HEAD}` is not `wte.weight` and frugl's GPT-2 ties the two"
                ));
            }
        }
        Ok(out)
    }

    /// The params of the checkpoint at `path` with the states that the program
    /// declares by their type. With `copy` each param that the state `copy` is a
    /// copy of has the value of the copy.
    pub fn load_states(&self, path: &Path, copy: Option<&str>) -> Result<Vec<Saved>, String> {
        let mut params = self.load_from(path)?;
        let declared = self.own_states().next().is_some();
        // A file of weights has those that it holds among its params.
        let states = match (copy, self.open_checkpoint(path)) {
            _ if copy.is_none() && !declared => return Ok(params),
            (_, Ok(ck)) => ck.states.read()?,
            (None, Err(_)) => return Ok(params),
            (Some(_), Err(e)) => return Err(e),
        };
        let mut found = false;
        for s in states {
            match (s.name.split_once('.'), copy) {
                (Some((of, param)), Some(copy)) if of == copy => {
                    let p = params.iter_mut().find(|p| p.name == param);
                    *p.ok_or_else(|| format!("no param `{param}`"))? = Saved {
                        name: param.to_string(),
                        ..s
                    };
                    found = true;
                }
                (None, _) if is_own(&s.name) => params.push(s),
                _ => {}
            }
        }
        match copy {
            Some(copy) if !found => Err(format!(
                "the program has no copy of its params `{copy}`, such as `state {copy} = model;`"
            )),
            _ => Ok(params),
        }
    }

    /// Writes the root params of `params`, which must be the program's, and
    /// the states that it declares to
    /// a safetensors file: under the names they give with `from` or else
    /// their own, or with `hf_gpt2` as a Hugging Face GPT-2 model file
    /// without the padded rows of `wte`.
    pub fn write_safetensors(
        &self,
        params: &[Saved],
        path: &Path,
        hf_gpt2: bool,
    ) -> Result<(), String> {
        self.whole_in_params()?;
        let mine = self.own_params(params)?;
        if !hf_gpt2 {
            let read = |p: usize, range| Ok(mine[p].data.part(range));
            let mut tensors = self.named_tensors(&read, &[], None, true);
            for s in self.own_states() {
                let Some(s) = params.iter().find(|p| p.name == s.name) else {
                    continue;
                };
                tensors.push(Out {
                    name: s.name.clone(),
                    shape: s.shape.clone(),
                    data: Box::new(move || Ok(s.data.to_f32())),
                });
            }
            return self.write_tensors(path, DType::F32, &tensors);
        }
        let f32s: Vec<Cow<[f32]>> = mine.iter().map(|p| p.data.to_f32()).collect();
        if self.vocab.is_some() {
            return Err("a Hugging Face GPT-2 model reads GPT-2 tokens, \
                        the data is text"
                .into());
        }
        let [_, l, c, _] = self.gpt2_dims("Hugging Face")?;
        let v = self.classes;
        let mut tensors = Vec::new();
        for (k, names) in hf_names(l).into_iter().enumerate() {
            let p = &f32s[k];
            let n = p.len() / names.len();
            for (i, name) in names.into_iter().enumerate() {
                let layer = &p[i * n..][..n];
                let mut shape = if layered(k) {
                    mine[k].shape[1..].to_vec()
                } else {
                    mine[k].shape.clone()
                };
                let data: Values = if k == 0 {
                    shape[0] = v;
                    Box::new(move || Ok(Cow::Borrowed(&layer[..v * c])))
                } else if HF_GPT2[k].1 {
                    let rows = shape[0];
                    shape.reverse();
                    Box::new(move || Ok(Cow::Owned(transpose(layer, rows))))
                } else {
                    Box::new(move || Ok(Cow::Borrowed(layer)))
                };
                tensors.push(Out { name, shape, data });
            }
        }
        write_file(path, |w| {
            safetensors::write(w, &[("format", "pt")], &tensors)
                .map_err(|e| format!("{}: {}", path.display(), io_message(&e)))
        })
    }

    /// Writes the root params of `params` to a safetensors file for the
    /// PyTorch `model.py` of the program, as they are in it. Those in
    /// `renamed` get the second name there.
    pub fn write_torch(
        &self,
        params: &[Saved],
        renamed: &[(String, String)],
        path: &Path,
    ) -> Result<(), String> {
        let mine = self.own_params(params)?;
        let tensors: Vec<Out> = (mine.iter())
            .map(|p| Out {
                name: match renamed.iter().find(|r| r.0 == p.name) {
                    Some((_, name)) => name.clone(),
                    None => p.name.clone(),
                },
                shape: p.shape.clone(),
                data: Box::new(|| Ok(p.data.to_f32())),
            })
            .collect();
        self.write_tensors(path, DType::F32, &tensors)
    }

    /// Writes the root params of `params` as [`Trainer::write_safetensors`]
    /// does without `hf_gpt2`, with the program's LoRA updates merged into
    /// the weights they adapt and without the LoRA params. An update is a
    /// sum `x @ w.T + (x @ a.T) @ b.T * s` in the forward graph, of params
    /// `w`, `a` and `b`, or one index of their first axis, and a constant
    /// `s`. `w` becomes `w + s * b @ a`. Fails if the program has no such
    /// update, or if `w`, `a` or `b` is read anywhere else, since the
    /// merged model would then compute something else. Returns one line
    /// for each pair of LoRA params and the weight they were merged into.
    /// With `bf16` the file stores the values in bf16 and not in f32.
    pub fn write_merged(
        &self,
        params: &[Saved],
        path: &Path,
        bf16: bool,
    ) -> Result<Vec<String>, String> {
        self.whole_in_params()?;
        let mine = self.own_params(params)?;
        let updates = self.mergeable()?;
        let dtype = if bf16 { DType::BF16 } else { DType::F32 };
        self.write_named(path, &mine, &updates, dtype)?;
        Ok(self.merged_lines(&updates))
    }

    /// Writes the root params of `params` as a GGUF file, which llama.cpp,
    /// Ollama and LM Studio read, with the config, tokenizer and chat
    /// template of the Hugging Face model in `model`. The params must be
    /// that model's, under its names, or with `merge` its params and LoRA
    /// updates, merged as [`Trainer::write_merged`] merges them. The model
    /// must be a Llama, Qwen2.5, Qwen3, Qwen3 MoE, Qwen 3.5 or Gemma 3. The
    /// matrices are stored as `weights` says, with q4 in blocks of 5 or 4 bits
    /// per value. The chat template writes `system` for a conversation without a
    /// system message.
    /// `trained` are the weights that the model was trained with. Params that
    /// are in a file are read, merged and written one tensor after another.
    pub fn write_gguf(
        &self,
        params: &mut Params,
        merge: bool,
        (model, learned): (&Path, &crate::Usual),
        path: &Path,
        weights: Weights,
        trained: Weights,
    ) -> Result<Gguf, String> {
        self.whole_in_params()?;
        self.owns(params.held.iter().flat_map(Held::shapes).collect())?;
        let updates = match merge {
            true => self.mergeable()?,
            false => Vec::new(),
        };
        // LoRA learned next to the weights as they were stored.
        let small = matches!(weights, Weights::Q8 | Weights::Q4);
        let stored = small.then(|| {
            let mut stored = stored_dtypes(&self.fwd, &self.kv, trained);
            // A program with `store` says itself how some are stored.
            for (d, p) in stored.iter_mut().zip(&self.fwd.params) {
                if p.ty.dtype.is_quantized() {
                    *d = p.ty.dtype;
                }
            }
            stored
        });
        let stored = stored.as_deref();
        let params = RefCell::new(params);
        let read = self.read_of(&params);
        let tensors = self.named_tensors(&read, &updates, stored, true);
        let small = small.then(|| Small {
            base: self.named_tensors(&read, &updates, stored, false),
            reads: self.named_reads(&read, &updates),
        });
        let rounded =
            crate::hf::write_gguf(path, model, &tensors, weights, small.as_ref(), learned)?;
        Ok(Gguf {
            merged: self.merged_lines(&updates),
            rounded,
        })
    }

    /// The params with which this program computes what llama.cpp does with
    /// the file at `path`, which [`Trainer::write_gguf`] made of `params` as
    /// `gguf` says: the tensors of the file, and LoRA updates of 0 where
    /// they are merged. With `bf16` they take half the memory and are not
    /// exact.
    pub fn gguf_params(
        &self,
        params: Params,
        merge: bool,
        gguf: &Gguf,
        path: &Path,
        bf16: bool,
    ) -> Result<Params, String> {
        let io = |e: std::io::Error| format!("{}: {}", path.display(), io_message(&e));
        let mut file = std::fs::File::open(path).map_err(io)?;
        let updates = match merge {
            true => crate::lora::updates(&self.fwd)?,
            false => Vec::new(),
        };
        self.owns(params.held.iter().flat_map(Held::shapes).collect())?;
        let params = RefCell::new(params);
        let mut held = Vec::with_capacity(self.fwd.params.len());
        for (p, info) in self.fwd.params.iter().enumerate() {
            let (names, shape) = self.file_tensors(info);
            let n: usize = shape.iter().product();
            let rounded = |name: &String| gguf.rounded.iter().find(|r| r.name == *name);
            let all = 0..info.ty.elems();
            // The others are in the file as they are here.
            let mut data = match is_low(info)
                || updates.iter().any(|u| u.b.param == p)
                || names.iter().all(|n| rounded(n).is_some())
            {
                true => vec![0.0; all.len()],
                false => {
                    let read = |p: usize, range| {
                        let part = params.borrow_mut().part(&self.fwd.params[p].name, range);
                        part.map(Cow::Owned).map_err(std::io::Error::other)
                    };
                    let data = read(p, all.clone()).map_err(io)?;
                    let data = self.whole(&read, p, all.clone(), data).map_err(io)?;
                    let data = merged(&self.fwd, &read, &updates, p, all, data);
                    data.map_err(io)?.into_owned()
                }
            };
            for (i, name) in names.iter().enumerate() {
                if let Some(r) = rounded(name) {
                    let values = r.read(&mut file).map_err(io)?;
                    data[i * n..][..n].copy_from_slice(&values);
                }
            }
            let data = SavedData::F32(data);
            let data = if bf16 { data.into_bf16() } else { data };
            held.push(Saved {
                name: info.name.clone(),
                shape: info.ty.shape.clone(),
                data,
            });
            // The model is not in memory a second time.
            if !updates.iter().any(|u| u.a.param == p || u.b.param == p) {
                let mut params = params.borrow_mut();
                drop(params.take("param", &info.name, &info.ty.shape)?);
            }
        }
        Ok(held.into())
    }

    /// Writes the LoRA updates of `params`, which must be the program's, as a
    /// GGUF file that llama.cpp adds to the model in the GGUF file `base` with
    /// `--lora`. Fails if the program trains anything else or `base` is another
    /// model.
    pub fn write_gguf_adapter(
        &self,
        params: &mut Params,
        base: &Path,
        path: &Path,
    ) -> Result<(), String> {
        self.owns(params.held.iter().flat_map(Held::shapes).collect())?;
        let updates = self.all_updates()?;
        let lora = |p: usize| updates.iter().any(|u| u.a.param == p || u.b.param == p);
        let whole = "Add --merge-lora to write the whole model";
        for (p, info) in self.fwd.params.iter().enumerate() {
            if !lora(p) && !self.frozen.contains(&info.name) {
                return Err(format!(
                    "the program also trains `{}`, and the file has only LoRA. {whole}",
                    info.name
                ));
            }
        }
        let params = RefCell::new(params);
        let read = self.read_of(&params);
        let mut adapted = Vec::with_capacity(updates.len());
        for u in &updates {
            let w = &self.fwd.params[u.w.param];
            if u.picked || u.turned {
                return Err(format!(
                    "frugl writes no LoRA file for `{}`, which holds a matrix for each expert or \
                     its columns as rows. {whole}",
                    w.name
                ));
            }
            let values = |part: crate::lora::Part| {
                let shape = &self.fwd.params[part.param].ty.shape;
                let shape = &shape[shape.len() - 2..];
                let n: usize = shape.iter().product();
                let at = part.index.unwrap_or(0) * n;
                let x = read(part.param, at..at + n).map_err(|e| io_message(&e))?;
                Ok::<_, String>((shape[0], x.into_owned()))
            };
            let ((rank, a), (_, b)) = (values(u.a)?, values(u.b)?);
            let (mut names, _) = self.file_tensors(w);
            adapted.push(crate::hf::Added {
                name: names.swap_remove(u.w.index.unwrap_or(0)),
                a,
                b,
                rank,
                scale: u.scale,
            });
        }
        let names: Vec<String> = (self.own_tensors().into_iter()).flat_map(|t| t.0).collect();
        let depth = crate::hf::layers(names.iter().map(String::as_str));
        self.is_model_of(&read, &updates, base)?;
        crate::hf::write_adapter(path, base, &adapted, depth)
    }

    /// Fails if the matrices that `updates` change are others in the GGUF file
    /// `base`, since llama.cpp adds a LoRA to any model of the same shape. Rounding to
    /// few bits turns a matrix a little, and that of another model has nothing in
    /// common with it. The first rows of each are enough to see that. One that is not
    /// there or has another shape is left to [`crate::hf::write_adapter`].
    fn is_model_of(&self, read: &ReadParam, updates: &[Update], base: &Path) -> Result<(), String> {
        let err = |e: String| format!("{}: {e}", base.display());
        let (mut both, mut own, mut other) = (0f64, 0f64, 0f64);
        for file in crate::hf::gguf_files(base)? {
            let mut st = crate::hf::open_gguf(&file).map_err(err)?;
            for u in updates {
                let (names, shape) = self.file_tensors(&self.fwd.params[u.w.param]);
                let k = u.w.index.unwrap_or(0);
                let Some(t) = st.get(&names[k]).filter(|t| t.shape == shape).cloned() else {
                    continue;
                };
                let n = shape[0].min(64) * shape[1];
                let from = k * shape[0] * shape[1];
                let range = from..from + n;
                let w = read(u.w.param, range.clone())
                    .and_then(|w| self.whole(read, u.w.param, range, w))
                    .map_err(|e| io_message(&e))?;
                for (&x, y) in w.iter().zip(st.read_range(&t, 0..n).map_err(err)?) {
                    let (x, y) = (f64::from(x), f64::from(y));
                    both += x * y;
                    own += x * x;
                    other += y * y;
                }
            }
        }
        if both < 0.5 * (own * other).sqrt() {
            return Err(err(
                "it is another model than the one that the LoRA was trained on. Give --base the \
                 GGUF file of that one"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The program's LoRA updates. Fails if one of them cannot be merged.
    fn all_updates(&self) -> Result<Vec<Update>, String> {
        let updates = crate::lora::updates(&self.fwd)?;
        crate::lora::all_merged(&self.fwd, &updates)?;
        Ok(updates)
    }

    /// The program's LoRA updates. Fails if the weights cannot take them up.
    fn mergeable(&self) -> Result<Vec<Update>, String> {
        let updates = self.all_updates()?;
        match updates.iter().find(|u| u.basis) {
            Some(u) => Err(format!(
                "`{}` is ternary and reads its input in another basis, so it cannot take up its \
                 LoRA. Leave out --merge-lora and write the LoRA for llama.cpp with --gguf",
                self.fwd.params[u.w.param].name
            )),
            None => Ok(updates),
        }
    }

    /// Fails for a model with n-gram embeddings, which are not among its
    /// params: a file without them would be another model.
    fn whole_in_params(&self) -> Result<(), String> {
        match grams::reads(&self.fwd) {
            true => Err(
                "frugl does not write a model with n-gram embeddings to a file of its own, since \
                 their table stays in the file of `model M from \"FILE\"`. Run the program itself, \
                 as in `frugl chat FILE.frugl --load run.ck`"
                    .into(),
            ),
            false => Ok(()),
        }
    }

    /// One line for each pair of LoRA params of `updates` and the weight
    /// they are merged into.
    fn merged_lines(&self, updates: &[Update]) -> Vec<String> {
        let name = |p: usize| &self.fwd.params[p].name;
        let mut lines: Vec<(String, usize)> = Vec::new();
        for u in updates {
            let line = format!(
                "`{}` and `{}` into `{}`, scale {}",
                name(u.a.param),
                name(u.b.param),
                name(u.w.param),
                u.scale
            );
            match lines.iter_mut().find(|l| l.0 == line) {
                Some(l) => l.1 += 1,
                None => lines.push((line, 1)),
            }
        }
        let lines = lines.into_iter().map(|(line, n)| match n {
            1 => line,
            n => format!("{line}, {n} updates"),
        });
        lines.collect()
    }

    /// The root params of `params`, in the program's order, after checking
    /// that they are the program's.
    fn own_params<'a>(&self, params: &'a [Saved]) -> Result<Vec<&'a Saved>, String> {
        self.owns(params.iter().map(|s| (&s.name[..], &s.shape[..])).collect())?;
        let own = |p: &ParamInfo| params.iter().find(|s| s.name == p.name);
        Ok(self.fwd.params.iter().filter_map(own).collect())
    }

    /// Checks that params of these names and shapes are the root params.
    fn owns(&self, params: Vec<(&str, &[usize])>) -> Result<(), String> {
        for p in &self.fwd.params {
            let (_, shape) = (params.iter().find(|s| s.0 == p.name))
                .ok_or_else(|| format!("the checkpoint has no param `{}`", p.name))?;
            check_shape("param", &p.name, shape, &p.ty.shape)?;
        }
        let states = (self.own_states()).filter(|s| params.iter().any(|p| p.0 == s.name));
        if params.len() != self.fwd.params.len() + states.count() {
            return Err("the checkpoint has params the program does not".into());
        }
        Ok(())
    }

    /// Reads the root params from `params`.
    fn read_of<'a>(
        &'a self,
        params: &'a RefCell<&mut Params>,
    ) -> impl Fn(usize, Range<usize>) -> std::io::Result<Cow<'a, [f32]>> + 'a {
        move |p, range| {
            let part = params.borrow_mut().part(&self.fwd.params[p].name, range);
            part.map(Cow::Owned).map_err(std::io::Error::other)
        }
    }

    /// The tensors of the root params, which `read` gives, under the names they
    /// give with `from` or else their own, with `updates` merged and without their LoRA
    /// params. The values of each are made when they are written, so the
    /// model is not in memory a second time. A param is first rounded to
    /// what a quantized dtype of `stored`, one for each param, holds. Without
    /// `learned` the updates are left out and not merged.
    fn named_tensors<'a, 'b: 'a>(
        &'a self,
        read: &'a ReadParam<'b>,
        updates: &'a [Update],
        stored: Option<&'a [DType]>,
        learned: bool,
    ) -> Vec<Out<'a>> {
        let mut tensors = Vec::new();
        for (p, info) in self.fwd.params.iter().enumerate() {
            if is_low(info) || updates.iter().any(|u| u.a.param == p || u.b.param == p) {
                continue;
            }
            let (names, shape) = self.file_tensors(info);
            let n = info.ty.elems() / names.len();
            for (i, name) in names.into_iter().enumerate() {
                let range = i * n..(i + 1) * n;
                let merge = if learned { updates } else { &[] };
                let data = move || {
                    let mut data = read(p, range.clone())?;
                    if let Some(d) = stored.map(|s| s[p]).filter(|d| d.is_quantized()) {
                        round_parts(d, data.to_mut());
                    }
                    let data = self.whole(read, p, range.clone(), data)?;
                    merged(&self.fwd, read, merge, p, range.clone(), data)
                };
                tensors.push(Out {
                    name,
                    shape: shape.clone(),
                    data: Box::new(data),
                });
            }
        }
        tensors
    }

    /// The `a` of each of `updates` under the name of the tensor that it
    /// adapts.
    fn named_reads<'a, 'b: 'a>(
        &self,
        read: &'a ReadParam<'b>,
        updates: &'a [Update],
    ) -> Vec<Out<'a>> {
        let mut reads = Vec::new();
        for (p, info) in self.fwd.params.iter().enumerate() {
            let (names, _) = self.file_tensors(info);
            for (i, name) in names.into_iter().enumerate() {
                let own = |u: &&Update| u.w.param == p && u.w.index.unwrap_or(0) == i;
                let Some(u) = updates.iter().find(own) else {
                    continue;
                };
                let shape = &self.fwd.params[u.a.param].ty.shape;
                let shape = shape[shape.len() - 2..].to_vec();
                let n: usize = shape.iter().product();
                let at = u.a.index.unwrap_or(0) * n;
                reads.push(Out {
                    name,
                    shape,
                    data: Box::new(move || read(u.a.param, at..at + n)),
                });
            }
        }
        reads
    }

    /// Writes [`Trainer::named_tensors`] to a safetensors file as `dtype`.
    fn write_named(
        &self,
        path: &Path,
        mine: &[&Saved],
        updates: &[Update],
        dtype: DType,
    ) -> Result<(), String> {
        let read = |p: usize, range| Ok(mine[p].data.part(range));
        self.write_tensors(path, dtype, &self.named_tensors(&read, updates, None, true))
    }

    /// Writes `tensors` to a safetensors file with the characters of a model
    /// trained on text.
    fn write_tensors(&self, path: &Path, dtype: DType, tensors: &[Out]) -> Result<(), String> {
        let vocab = self.vocab_meta();
        let mut meta = vec![("format", "pt")];
        if let Some(v) = &vocab {
            meta.push((VOCAB_KEY, v));
        }
        write_file(path, |w| {
            safetensors::write_as(w, &meta, dtype, tensors)
                .map_err(|e| format!("{}: {}", path.display(), io_message(&e)))
        })
    }
}

/// `v` as `F`. For f32 the values stay where they are.
fn floats<F: Float>(v: Vec<f32>) -> Vec<F> {
    v.into_iter().map(|x| F::from_f64(x as f64)).collect()
}

/// The magic number of an llm.c GPT-2 model file.
const LLMC_MAGIC: u32 = 20240326;

/// Bytes of the header of an llm.c model file.
const LLMC_HEADER: usize = 256 * 4;

/// llm.c's names of the GPT-2 tensors, in file order.
const LLMC_NAMES: [&str; 16] = [
    "wte", "wpe", "ln1w", "ln1b", "qkvw", "qkvb", "attprojw", "attprojb", "ln2w", "ln2b", "fcw",
    "fcb", "fcprojw", "fcprojb", "lnfw", "lnfb",
];

/// The metadata key of the characters of a model trained on text, in a
/// safetensors file with frugl's names.
pub(crate) const VOCAB_KEY: &str = "frugl.vocab";

/// For each of GPT-2's tensors in llm.c's order, its name in a Hugging Face
/// GPT-2 model, after `h.<layer>.` for the tensors of a layer, and whether
/// it is stored transposed, as a Conv1D weight `[in, out]`.
const HF_GPT2: [(&str, bool); 16] = [
    ("wte.weight", false),
    ("wpe.weight", false),
    ("ln_1.weight", false),
    ("ln_1.bias", false),
    ("attn.c_attn.weight", true),
    ("attn.c_attn.bias", false),
    ("attn.c_proj.weight", true),
    ("attn.c_proj.bias", false),
    ("ln_2.weight", false),
    ("ln_2.bias", false),
    ("mlp.c_fc.weight", true),
    ("mlp.c_fc.bias", false),
    ("mlp.c_proj.weight", true),
    ("mlp.c_proj.bias", false),
    ("ln_f.weight", false),
    ("ln_f.bias", false),
];

/// The Hugging Face name of GPT-2's output layer, whose weight is `wte`'s.
const HEAD: &str = "lm_head.weight";

/// The Hugging Face names of each of GPT-2's tensors in llm.c's order, one
/// per layer for the tensors of the layers.
fn hf_names(layers: usize) -> Vec<Vec<String>> {
    HF_GPT2
        .iter()
        .enumerate()
        .map(|(k, (name, _))| match layered(k) {
            true => (0..layers).map(|l| format!("h.{l}.{name}")).collect(),
            false => vec![name.to_string()],
        })
        .collect()
}

/// Whether GPT-2's `k`th tensor in llm.c's order has one row per layer.
fn layered(k: usize) -> bool {
    (2..14).contains(&k)
}

/// The transpose of the row-major matrix `m` of `rows` rows.
pub(crate) fn transpose(m: &[f32], rows: usize) -> Vec<f32> {
    let cols = m.len() / rows;
    (0..cols)
        .flat_map(|j| (0..rows).map(move |i| m[i * cols + j]))
        .collect()
}

/// Whether the model in the file at `path` reads the tokens of a tokenizer:
/// an llm.c file always does, and a safetensors file or index does unless
/// it keeps the characters of the text it was trained on. `None` for a
/// frugl checkpoint and for a file that cannot be read. Reads no weights.
pub fn reads_tokens(path: &Path) -> Option<bool> {
    let mut head = Vec::new();
    let file = std::fs::File::open(path).ok()?;
    file.take(9).read_to_end(&mut head).ok()?;
    if head.starts_with(&LLMC_MAGIC.to_le_bytes()) {
        return Some(true);
    }
    let st = match () {
        _ if is_safetensors(&head) => SafeTensors::open(path),
        _ if is_index(&head) => SafeTensors::open_index(path),
        _ => return None,
    };
    Some(st.ok()?.meta(VOCAB_KEY).is_none())
}

/// The characters of the text that the model in the file at `path` learned
/// from. `None` if it learned from something else. Reads no weights.
pub fn characters(path: &Path) -> Result<Option<Vocab>, String> {
    let at = |e: String| format!("{}: {e}", path.display());
    let file = std::fs::File::open(path).map_err(|e| at(io_message(&e)))?;
    let mut file = std::io::BufReader::new(file);
    let head = file.fill_buf().map_err(|e| at(io_message(&e)))?;
    if !head.starts_with(MAGIC.as_bytes()) {
        let st = match is_index(head) {
            true => SafeTensors::open_index(path),
            false if is_safetensors(head) => SafeTensors::open(path),
            false => return Ok(None),
        };
        let st = st.map_err(at)?;
        return st.meta(VOCAB_KEY).map(parse_vocab).transpose().map_err(at);
    }
    // The header of a checkpoint is lines up to `end`.
    let lines = file.split(b'\n').map_while(Result::ok);
    let lines = lines.map(|l| String::from_utf8_lossy(&l).into_owned());
    let vocab = (lines.take_while(|l| l != "end"))
        .find_map(|l| Some(l.strip_prefix("vocab ")?.split_once(' ')?.1.to_string()));
    vocab.map(|v| parse_vocab(&v)).transpose().map_err(at)
}

/// The characters of the metadata `frugl.vocab`.
fn parse_vocab(v: &str) -> Result<Vocab, String> {
    let chars = v
        .split(' ')
        .map(|c| {
            c.parse()
                .ok()
                .and_then(char::from_u32)
                .ok_or_else(|| format!("bad character `{c}` in the metadata `{VOCAB_KEY}`"))
        })
        .collect::<Result<_, _>>()?;
    Ok(Vocab { chars })
}

/// The seed of the values of param `name` in a run with `seed` that starts
/// it from its init: the run seed mixed with the name, so that each param
/// draws its own values.
fn param_seed(seed: u64, name: &str) -> u64 {
    name.bytes().fold(seed ^ 0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01B3)
    })
}

/// Checks that ternary holds the params of `g` as they are without a file.
pub fn check_drawn(g: &Graph) -> Result<(), String> {
    let drawn = (g.params.iter())
        .find(|p| matches!(&p.source, ParamSource::Init(init) if drawn_ternary(&p.ty, init)));
    drawn.map_or(Ok(()), |p| Err(not_ternary(&p.name)))
}

/// Whether a tensor of type `ty` is drawn at random but holds only three values.
fn drawn_ternary(ty: &TensorType, init: &Init) -> bool {
    ty.dtype == DType::Ternary
        && matches!(init, Init::Normal { std: x } | Init::Uniform { most: x } if *x > 0.0)
}

/// Why the values of the param `name` cannot be stored in ternary.
pub(crate) fn not_ternary(name: &str) -> String {
    format!(
        "`{name}` has more than three values in a row of 128, so ternary does not hold them. \
         Write `store q4 for frozen;` in the train block or use `--weights q4`"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{Out, write_as};
    use std::sync::Mutex;

    /// Gives a file whole or a piece of it with zeros around, and writes down
    /// what it gave.
    struct Given(std::path::PathBuf, Mutex<Vec<Range<u64>>>);

    impl Given {
        fn some(&self, range: Range<u64>) -> Result<std::fs::File, String> {
            let all = std::fs::read(self.0.join("whole")).unwrap();
            let (from, end) = (range.start as usize, all.len().min(range.end as usize));
            let some = [&vec![0; from][..], &all[from..end]].concat();
            std::fs::write(self.0.join("some"), some).unwrap();
            self.1.lock().unwrap().push(range);
            std::fs::File::open(self.0.join("some")).map_err(|e| e.to_string())
        }
    }

    impl Files for Given {
        fn head(&self, _: &str) -> Result<(std::fs::File, u64), String> {
            let file = std::fs::File::open(self.0.join("whole")).unwrap();
            let bytes = file.metadata().unwrap().len();
            Ok((file, bytes))
        }
        fn bring(&self, _: &str) -> Result<std::fs::File, String> {
            self.some(0..u64::MAX)
        }
        fn piece(&self, _: &str, range: Range<u64>) -> Result<std::fs::File, String> {
            self.some(range)
        }
        fn check(&self) -> Result<(), String> {
            Ok(())
        }
        fn left(&self) -> u64 {
            0
        }
        fn end(&self) {}
        fn model(&self) -> String {
            String::new()
        }
    }

    /// The factors of a quantized tensor lie apart from its codes, so a disk with room for
    /// a piece of the file alone is refused before anything comes.
    #[test]
    fn a_quantized_file_does_not_come_in_pieces() {
        let dir = std::env::temp_dir().join(format!("frugl-whole-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut head =
            r#"{"w.weight": {"dtype": "U8", "shape": [2, 16], "data_offsets": [0, 32]}, \
"w.weight_scale": {"dtype": "U8", "shape": [2, 1], "data_offsets": [32, 34]}}"#
                .replace("\\\n", "");
        head += &" ".repeat(head.len().next_multiple_of(8) - head.len());
        let size = (head.len() as u64).to_le_bytes();
        let file = [&size[..], head.as_bytes(), &[0x21; 32], &[127; 2]].concat();
        std::fs::write(dir.join("whole"), file).unwrap();
        let map =
            r#"{"weight_map": {"w.weight": "w.safetensors", "w.weight_scale": "w.safetensors"}}"#;
        std::fs::write(dir.join("index"), map).unwrap();
        let bring = |piece: u64| {
            let given = Arc::new(Given(dir.clone(), Mutex::default()));
            let st = SafeTensors::open_later(&dir.join("index"), Some(&*given)).unwrap();
            let (shape, tensors) = (vec![2, 32], st.tensors.clone());
            let name = "w".to_string();
            let read = vec![FileParam {
                name,
                shape,
                tensors,
            }];
            let mut params = Params::from(Vec::new());
            params.held = vec![Held::File(st, read)];
            params.files = Some(given.clone());
            let mut got = Vec::new();
            let done = params.bring(None, piece, |_, range, _, read| {
                got.extend(read(range)?);
                Ok(Vec::new())
            });
            (done.map(|_| got), given.1.lock().unwrap().len())
        };
        assert_eq!(bring(u64::MAX).0.unwrap(), [0.5, 1.0].repeat(32));
        let (got, pieces) = bring(1 << 20);
        let e = got.unwrap_err();
        assert!(
            e.contains("`w.weight` is quantized, so its file has to come whole"),
            "{e}"
        );
        assert_eq!(pieces, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The pieces of a file give each value once, whole blocks at a time, and the
    /// same values for the hash as the whole file.
    #[test]
    fn a_file_in_pieces_gives_what_it_gives_whole() {
        let dir = std::env::temp_dir().join(format!("frugl-bring-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shapes = [
            ("a", vec![3]),
            ("b", vec![40, 64]),
            ("c", vec![1, 32]),
            ("d", vec![9, 96]),
        ];
        let value = |i: usize, k: usize| (k * 1000 + i % 997) as f32;
        let tensors: Vec<Out> = (shapes.iter().enumerate())
            .map(|(k, (name, shape))| {
                let n = shape.iter().product();
                let data = move || Ok(Cow::Owned((0..n).map(|i| value(i, k)).collect()));
                Out {
                    name: name.to_string(),
                    shape: shape.clone(),
                    data: Box::new(data),
                }
            })
            .collect();
        let mut file = Vec::new();
        write_as(&mut file, &[], DType::F32, &tensors).unwrap();
        std::fs::write(dir.join("whole"), &file).unwrap();
        // Of a tensor that the run does not read it brings the bytes all the same.
        let map: Vec<String> = (shapes.iter())
            .map(|(n, _)| format!(r#""{n}": "w.safetensors""#))
            .collect();
        let index = format!(r#"{{"weight_map": {{{}}}}}"#, map.join(", "));
        std::fs::write(dir.join("index"), index).unwrap();
        let bring = |piece: u64| {
            let given = Arc::new(Given(dir.clone(), Mutex::default()));
            let st = SafeTensors::open_later(&dir.join("index"), Some(&*given)).unwrap();
            let read = (st.tensors.iter().filter(|t| t.name != "c"))
                .map(|t| FileParam {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    tensors: vec![t.clone()],
                })
                .collect();
            let mut params = Params::from(Vec::new());
            params.held = vec![Held::File(st, read)];
            params.files = Some(given.clone());
            let mut got: BTreeMap<String, (Vec<f32>, usize)> = BTreeMap::new();
            let done = params.bring(None, piece, |name, range, last, read| {
                let (values, ends) = got.entry(name.into()).or_default();
                assert_eq!((values.len(), range.start % QBLOCK), (range.start, 0));
                values.extend(read(range)?);
                *ends += last as usize;
                Ok(Vec::new())
            });
            assert_eq!(done.unwrap().len(), 3);
            let given = given.1.lock().unwrap().clone();
            (got, params.seen, given)
        };
        let (want, seen, _) = bring(u64::MAX);
        assert!((want["b"].0.iter().enumerate()).all(|(i, x)| *x == value(i, 1)));
        for piece in [600, 1000, 4099, 1 << 20] {
            let (got, hashed, given) = bring(piece);
            assert!(got == want && hashed == seen, "{piece}");
            assert!(got.values().all(|v| v.1 == 1), "{piece}");
            assert!(given.iter().all(|r| r.end - r.start <= piece));
            assert!(given.windows(2).all(|w| w[0].end == w[1].start));
            let ends = (given[0].start, given.last().unwrap().end);
            assert_eq!(ends, (0, file.len() as u64));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
