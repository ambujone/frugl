//! Learned files: a safetensors file with only the params that a run
//! trained, which runs together with the model the run started from.
//!
//! A fine-tune with `freeze` changes few of the model's values, so a
//! checkpoint mostly holds a copy of a file that is already there. A
//! learned file leaves those params out. [`Trainer::open_from`] reads them
//! from the file of the program's `model ... from` clause. To find a file
//! with other weights than the run started from, the metadata [`BASE_KEY`]
//! holds a hash of the values at the [`places`] of each tensor left out.
//!
//! The tensors have the names of [`Trainer::write_safetensors`], except
//! the params of LoRA updates of a model under Hugging Face's names. Those
//! have the names and shapes of a PEFT adapter: `lora_A` is `[r, in]` and
//! `lora_B` is `[out, r]`, as frugl's `a` and `b` are. PEFT reads a
//! directory that holds the file as `adapter_model.safetensors` and the
//! rank and scale in `adapter_config.json`, so a file saved under that
//! name gets the other one next to it. PEFT finds the modules by name, so
//! after a run that started from a multimodal model the names are those of
//! its text model in the whole model. Either names load with either model.

use crate::checkpoint::{Params, PieceOut, VOCAB_KEY, is_low, write_values};
use crate::hf::{text_name, whole_name};
use crate::json::quote;
use crate::lora::{Part, Update, updates};
use crate::safetensors::{SafeTensors, write_head};
use crate::{Saved, Trainer, io_message, write_file};
use frugl_ir::{DType, ParamInfo};
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// The metadata key of the hash of the params that a learned file leaves
/// out.
pub(crate) const BASE_KEY: &str = "frugl.base";

/// The metadata key of the number of steps that the run had done.
pub(crate) const STEP_KEY: &str = "frugl.step";

/// The metadata key of the scales of the LoRA updates, which no tensor shows.
pub(crate) const SCALE_KEY: &str = "frugl.lora_scale";

/// The number of places in a tensor whose values the hash covers, and the
/// number of values at each. Files hold the hash, so a change of either
/// makes the files that exist useless.
const PLACES: usize = 16;
const AT_PLACE: usize = 64;

/// What PEFT puts before the name of the module that an update adapts.
pub(crate) const PEFT_PREFIX: &str = "base_model.model.";
pub const PEFT_FILE: &str = "adapter_model.safetensors";
pub const PEFT_CONFIG: &str = "adapter_config.json";

/// What a run saves to a learned file, as [`Trainer::learned`] finds it
/// before the run.
#[derive(Clone, PartialEq, Debug)]
pub struct Learned {
    /// The params that the file holds.
    pub params: Vec<String>,
    /// The hash of the others, or `None` if the file holds every param.
    base: Option<BaseHash>,
    /// Whether the run starts from a multimodal model's file.
    multimodal: bool,
    /// The `adapter_config.json` of a file saved as PEFT names it.
    config: Option<String>,
    /// Whether that config names no base model.
    pub unnamed: bool,
}

impl Learned {
    /// The hash of the params that the file leaves out, if they are read.
    pub fn base(&self) -> Option<&str> {
        self.base.as_ref()?.get().map(String::as_str)
    }

    /// The `adapter_config.json` that belongs to the file, if PEFT reads it.
    pub fn config(&self) -> Option<&str> {
        self.config.as_deref()
    }
}

/// The names and the shape of the tensors of a param in a file.
type Tensors = (Vec<String>, Vec<usize>);

/// The hash of the params that a file leaves out. It is empty until a run that
/// downloads the model one file at a time has read them.
pub(crate) type BaseHash = Arc<OnceLock<String>>;

/// What a checkpoint leaves out, as [`Trainer::base`] finds it before the
/// run: the frozen params that are in the file the program's model starts
/// from.
#[derive(Clone, PartialEq, Debug)]
pub struct Base {
    /// Their hash.
    pub(crate) hash: BaseHash,
    pub(crate) frozen: Vec<Frozen>,
}

/// A frozen param that a checkpoint leaves out.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Frozen {
    pub name: String,
    /// The dtype that the run stored it in, after those of the runs before.
    pub stored: Vec<DType>,
    pub shape: Vec<usize>,
}

impl Base {
    pub(crate) fn hash(&self) -> &str {
        self.hash.get().map_or("", |h| h)
    }

    pub(crate) fn has(&self, param: &str) -> bool {
        self.frozen.iter().any(|f| f.name == param)
    }
}

/// The values that the hash covers of a tensor with `len` values: all of a
/// small tensor, and otherwise [`PLACES`] ranges at even distances, from
/// the first value to the last. Reading them takes little time next to
/// reading the model. An edit between two places goes unnoticed.
pub(crate) fn places(len: usize) -> Vec<Range<usize>> {
    if len <= PLACES * AT_PLACE {
        return std::iter::once(0..len).collect();
    }
    (0..PLACES)
        .map(|i| i * (len - AT_PLACE) / (PLACES - 1))
        .map(|at| at..at + AT_PLACE)
        .collect()
}

/// Whether `a` and `b` are the same file, which exists, also through a link.
pub fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    if let (Ok(a), Ok(b)) = (a.metadata(), b.metadata()) {
        use std::os::unix::fs::MetadataExt;
        return (a.dev(), a.ino()) == (b.dev(), b.ino());
    }
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

impl Trainer {
    /// What a run that starts from `from` saves to the learned file `path`:
    /// every param but the frozen ones that `from` holds, which stay as
    /// they are there. Without `from` the run starts from no file, and the
    /// learned file holds every param. A run that resumes a checkpoint with
    /// every param may have other frozen values than the file of
    /// `model ... from`, so it cannot leave them out.
    pub fn learned(&self, path: &Path, from: Option<&mut Params>) -> Result<Learned, String> {
        let shown = path.display();
        let from = from.filter(|f| f.frozen.as_ref().is_none_or(|f| !f.is_empty()));
        if self.base.as_ref().is_some_and(|b| same_file(b, path)) {
            return Err(format!(
                "{shown} is the model that the program starts from, so save to another file"
            ));
        }
        if let (None, Some(base), false) = (&from, &self.base, self.frozen.is_empty()) {
            return Err(format!(
                "a run that resumes a checkpoint with every param cannot save only what it \
                 trained: its frozen params may not be those of {}. Save to a name that does \
                 not end in .safetensors, such as {}",
                base.display(),
                path.with_extension("ck").display()
            ));
        }
        let params = self.not_in(from.as_deref());
        let multimodal = from.as_ref().is_some_and(|f| f.multimodal);
        let base_model = from.as_ref().and_then(|f| f.base_model.clone());
        let base = match from {
            Some(from) if params.len() < self.fwd.params.len() => {
                Some(self.base_hash(from, |p| params.iter().any(|q| q == p), None)?)
            }
            _ => None,
        };
        let peft = path.file_name().is_some_and(|f| f == PEFT_FILE);
        let unnamed = peft && base_model.is_none();
        let config = match peft {
            true => Some(self.peft_config(&params, multimodal, base_model).ok_or_else(|| {
                format!(
                    "{shown}: PEFT reads a file of this name as a LoRA adapter, but the program \
                     does not train only LoRA of one rank and scale on weights that `from` \
                     names, other than the experts of a mixture. Save to another name, such as {}",
                    path.with_file_name("learned.safetensors").display()
                )
            })?),
            false => None,
        };
        Ok(Learned {
            params,
            base,
            multimodal,
            config,
            unnamed,
        })
    }

    /// The params that a file which a run from `from` saves has to hold: all
    /// but the frozen ones that `from` has from the model's file.
    fn not_in(&self, from: Option<&Params>) -> Vec<String> {
        let held = match from {
            None => Vec::new(),
            Some(Params {
                frozen: Some(f), ..
            }) => f.iter().map(|f| f.name.as_str()).collect(),
            Some(f) => f.names(),
        };
        let kept = |p: &str| held.contains(&p) && self.frozen.iter().any(|f| f == p);
        (self.fwd.params.iter())
            .filter(|p| !kept(&p.name))
            .map(|p| p.name.clone())
            .collect()
    }

    /// What a run that starts from `from` leaves out of the checkpoint
    /// `path`: the frozen params that the file of `model ... from` holds. It
    /// is `None` if there are none, or if the checkpoint replaces that file.
    pub fn base(&self, path: &Path, from: &mut Params) -> Result<Option<Base>, String> {
        if !self.base.as_ref().is_some_and(|b| !same_file(b, path)) {
            return Ok(None);
        }
        let saved = self.not_in(Some(from));
        let left_out = |p: &&ParamInfo| !saved.contains(&p.name);
        // Every graph stores a frozen param in the same dtype.
        let frozen: Vec<Frozen> = (self.fwd.params.iter().filter(left_out))
            .map(|p| {
                let before = from.frozen.iter().flatten().find(|f| f.name == p.name);
                let mut stored = before.map_or(Vec::new(), |f| f.stored.clone());
                if stored.last() != Some(&p.ty.dtype) {
                    stored.push(p.ty.dtype);
                }
                Frozen {
                    name: p.name.clone(),
                    stored,
                    shape: p.ty.shape.clone(),
                }
            })
            .collect();
        if frozen.is_empty() {
            return Ok(None);
        }
        let hash = self.base_hash(from, |p| saved.iter().any(|q| q == p), None)?;
        Ok(Some(Base { hash, frozen }))
    }

    /// A hash of the values at the [`places`] of each tensor of the params
    /// of `base` that `learned` does not take. It is the same for any file
    /// that holds the same values. Fails if `base` lacks one of the params,
    /// and with the text of `want` if the hash is not the one there.
    fn base_hash(
        &self,
        base: &mut Params,
        learned: impl Fn(&str) -> bool,
        want: Option<(&BaseHash, String)>,
    ) -> Result<BaseHash, String> {
        // A matrix has its low values in the file.
        let left_out = |p: &&ParamInfo| !learned(&p.name) && !is_low(p);
        let of = self.fwd.params.iter().filter(left_out);
        let of = of.map(|p| (p.name.clone(), self.file_tensors(p).0.len()));
        base.hash_later(of.collect(), want)
    }

    /// Whether the frozen params of `params` are those of the file that the
    /// program's model starts from. A checkpoint of another program can have
    /// its own.
    pub fn is_on_base(&self, params: &mut Params) -> bool {
        let saved = self.not_in(Some(params));
        let held = |p: &str| saved.iter().any(|q| q == p);
        let base = self.base.as_deref().filter(|b| b.exists());
        let hash = self.base_hash(params, held, None);
        let (Some(base), Ok(hash)) = (base, hash) else {
            return false;
        };
        self.open_rest(base, base, "", &hash, held).is_ok()
    }

    /// The names and shape of the tensors of each root param in a learned
    /// file: those that PEFT gives the params of a LoRA update of a weight
    /// that the program names with `from`, and otherwise those of
    /// [`Trainer::file_tensors`]. `multimodal` gives PEFT's names for the
    /// model that has this one as its text model.
    pub(crate) fn learned_tensors(&self, multimodal: bool) -> Vec<(Vec<String>, Vec<usize>)> {
        let updates = updates(&self.fwd).unwrap_or_default();
        (self.fwd.params.iter().enumerate())
            .map(|(k, p)| {
                let adapter = match self.tensors.iter().any(|t| t.0 == p.name) {
                    true => None,
                    false => (self.peft_tensors(&updates, k, |u| u.a, "lora_A", multimodal))
                        .or_else(|| self.peft_tensors(&updates, k, |u| u.b, "lora_B", multimodal)),
                };
                match adapter {
                    Some(names) => (names, p.ty.shape[p.ty.rank() - 2..].to_vec()),
                    None => self.file_tensors(p),
                }
            })
            .collect()
    }

    /// PEFT's names of the tensors of root param `k`, if it is the `side`
    /// of exactly one update at each index of its first axis, or of one
    /// update as a whole.
    fn peft_tensors(
        &self,
        updates: &[Update],
        k: usize,
        side: impl Fn(&Update) -> Part,
        name: &str,
        multimodal: bool,
    ) -> Option<Vec<String>> {
        let mine: Vec<&Update> = updates.iter().filter(|u| side(u).param == k).collect();
        let n = match side(mine.first()?).index {
            Some(_) => self.fwd.params[k].ty.shape[0],
            None => 1,
        };
        // frugl writes no PEFT names for a matrix of each expert.
        if mine.len() != n || mine[0].picked {
            return None;
        }
        (0..n)
            .map(|i| {
                let u = mine.iter().find(|u| side(u).index.unwrap_or(0) == i)?;
                let module = match (self.module(u.w)?, multimodal) {
                    (module, true) => whole_name(&module),
                    (module, false) => module,
                };
                Some(format!("{PEFT_PREFIX}{module}.{name}.weight"))
            })
            .collect()
    }

    /// The Hugging Face module whose weight is `w`, if the program names
    /// the weight's tensor with `from`.
    fn module(&self, w: Part) -> Option<String> {
        let p = &self.fwd.params[w.param];
        self.tensors.iter().find(|t| t.0 == p.name)?;
        let (names, shape) = self.file_tensors(p);
        let name = names.get(w.index.unwrap_or(0))?;
        (shape.len() == 2).then(|| name.strip_suffix(".weight").map(String::from))?
    }

    /// The `adapter_config.json` of a file that holds `params`, if they are
    /// all LoRA params under PEFT's names and share a rank and a scale. A run
    /// that started from an adapter knows the name of its `base` model.
    fn peft_config(
        &self,
        params: &[String],
        multimodal: bool,
        base: Option<String>,
    ) -> Option<String> {
        let tensors = self.learned_tensors(multimodal);
        let peft = |(p, t): (&frugl_ir::ParamInfo, &(Vec<String>, Vec<usize>))| {
            !params.contains(&p.name) || t.0.iter().all(|n| n.starts_with(PEFT_PREFIX))
        };
        if !self.fwd.params.iter().zip(&tensors).all(peft) {
            return None;
        }
        let updates = updates(&self.fwd).ok()?;
        let rank = |u: &Update| tensors[u.a.param].1[0];
        let first = updates.first()?;
        let (r, scale) = (rank(first), first.scale);
        let mut targets: Vec<String> = Vec::new();
        for u in &updates {
            let module = self.module(u.w)?;
            let target = module.rsplit('.').next()?.to_string();
            if rank(u) != r || u.scale != scale {
                return None;
            }
            if !targets.contains(&target) {
                targets.push(target);
            }
        }
        // PEFT adapts every module whose name ends in a name of a list. The
        // other parts of a multimodal model have such modules too, so a
        // pattern for the whole name leaves them out.
        let targets = match multimodal || self.names_multimodal() {
            true => quote(&format!(
                r"(.*\.language_model\..*\.)?({})",
                targets.join("|")
            )),
            false => {
                let names: Vec<String> = targets.iter().map(|t| quote(t)).collect();
                format!("[{}]", names.join(", "))
            }
        };
        let base = base.map_or("null".into(), |b| quote(&b));
        // PEFT's name for a weight that is stored as [in, out].
        let turned = match first.turned {
            true => "  \"fan_in_fan_out\": true,\n",
            false => "",
        };
        // PEFT multiplies the update by lora_alpha / r.
        Some(format!(
            "{{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \
             \"base_model_name_or_path\": {base},\n  \"r\": {r},\n  \"lora_alpha\": {},\n  \
             \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"inference_mode\": true,\n{turned}  \
             \"target_modules\": {targets}\n}}\n",
            scale * r as f64
        ))
    }

    /// Writes the params of `params` that `learned` names, those after
    /// `step` steps, to the learned file `path`.
    pub fn write_learned(
        &self,
        params: &[Saved],
        learned: &Learned,
        path: &Path,
        step: u64,
    ) -> Result<(), String> {
        self.write_learned_pieces(learned, path, step, |name, out| {
            let p = params.iter().find(|p| p.name == name);
            let p = p.ok_or_else(|| format!("the checkpoint has no param `{name}`"))?;
            out(&p.data.to_f32())
        })
    }

    /// As [`Trainer::write_learned`], with the values of each param that
    /// `values(name, out)` passes to `out`, in order and in as many pieces
    /// as it likes. Writing holds no more than the piece it is given.
    pub(crate) fn write_learned_pieces(
        &self,
        learned: &Learned,
        path: &Path,
        step: u64,
        mut values: impl FnMut(&str, &mut PieceOut) -> Result<(), String>,
    ) -> Result<(), String> {
        let io = |e: std::io::Error| format!("{}: {}", path.display(), io_message(&e));
        write_file(path, |file| {
            self.write_learned_head(learned, step, file).map_err(io)?;
            // The tensors of a param follow each other, in the order of its
            // values.
            let kept = self.written(learned);
            let params = kept.iter().map(|(p, _)| (&p.name[..], &p.ty.shape[..]));
            write_values(file, path, params, |i, out| values(&kept[i].0.name, out))
        })?;
        if let Some(config) = &learned.config {
            let path = path.with_file_name(PEFT_CONFIG);
            crate::write_own(&path, config.as_bytes())?;
        }
        Ok(())
    }

    /// The head of the learned file of `learned` as JSON and the names of the
    /// params whose values follow it in f32, for a page that writes the file.
    pub fn learned_head(&self, learned: &Learned) -> Result<(String, Vec<String>), String> {
        let mut head = Vec::new();
        self.write_learned_head(learned, 0, &mut head)
            .map_err(|e| io_message(&e))?;
        let names = self.written(learned).into_iter();
        let names = names.map(|(p, _)| p.name.clone());
        let head = String::from_utf8(head.split_off(8)).map_err(|e| e.to_string())?;
        Ok((head, names.collect()))
    }

    /// The params in the learned file of `learned`, each with the names and
    /// the shape of its tensors there.
    fn written(&self, learned: &Learned) -> Vec<(&ParamInfo, Tensors)> {
        // A file with every param is a plain model file, as `frugl export`
        // writes it.
        let tensors = match &learned.base {
            Some(_) => self.learned_tensors(learned.multimodal),
            None => self.own_tensors(),
        };
        (self.fwd.params.iter().zip(tensors))
            .filter(|(p, _)| learned.params.contains(&p.name))
            .collect()
    }

    /// Writes the start of the learned file of `learned` after `step` steps.
    fn write_learned_head(
        &self,
        learned: &Learned,
        step: u64,
        file: &mut impl std::io::Write,
    ) -> std::io::Result<()> {
        let kept = self.written(learned);
        let heads = (kept.iter())
            .flat_map(|(_, (names, shape))| names.iter().map(|n| (n.as_str(), shape.as_slice())));
        let vocab = self.vocab_meta();
        let step = step.to_string();
        let mut meta = vec![("format", "pt"), (STEP_KEY, step.as_str())];
        meta.extend(vocab.as_deref().map(|v| (VOCAB_KEY, v)));
        meta.extend((learned.base.as_ref()).and_then(|h| Some((BASE_KEY, &**h.get()?))));
        let scales = self.lora_scales();
        meta.extend(scales.as_deref().map(|s| (SCALE_KEY, s)));
        write_head(file, &meta, DType::F32, heads)
    }

    /// The params of the learned file `st` at `path`, whose metadata has
    /// the hash `hash`, and those it leaves out from the file that the
    /// program's model starts from.
    pub(crate) fn open_learned(
        &self,
        mut st: SafeTensors<File>,
        path: &Path,
        hash: &str,
    ) -> Result<Params, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        const ONLY: &str = "this file has only the params that a run trained";
        let base = self.base_file(path, ONLY)?;
        self.check_saved_scale(&st, path)?;
        self.check_vocab(&st).map_err(at)?;
        for t in &mut st.tensors {
            let module = t.name.strip_prefix(PEFT_PREFIX).and_then(text_name);
            if let Some(module) = module.filter(|_| !self.names_multimodal()) {
                t.name = format!("{PEFT_PREFIX}{module}");
            }
        }
        let tensors = self.learned_tensors(false);
        let params = self.named_params(&mut st, &tensors).map_err(|e| {
            at(format!(
                "{e}. Load the file with the program that trained it: {ONLY}"
            ))
        })?;
        let mut learned = Params::in_file(st, params).map_err(at)?;
        let names: Vec<String> = learned.names().into_iter().map(String::from).collect();
        let hash = BaseHash::new(OnceLock::from(hash.to_string()));
        let rest = self.open_rest(base, path, ONLY, &hash, |p| names.iter().any(|n| n == p))?;
        learned.append(rest);
        learned.base_model = crate::adapter::saved_base(path);
        Ok(learned)
    }

    /// The file that the program's model starts from, for the file `path`,
    /// which leaves out params that are there. `only` says so in errors.
    pub(crate) fn base_file(&self, path: &Path, only: &str) -> Result<&Path, String> {
        let at = |e: String| Err(format!("{}: {only}{e}", path.display()));
        match &self.base {
            Some(b) if same_file(b, path) => at(format!(
                ", so no model can start from it. `model ... from` must name the model that the \
                 run started from. To start a new run from what this one learned, write the \
                 whole model with `frugl export PROGRAM --load {} -o whole.safetensors` and the \
                 program that trained it, then start from that file",
                path.display()
            )),
            Some(b) if b.exists() => Ok(b),
            Some(b) => at(format!(
                ". It needs the model that the run started from, but there is no {}. Put that \
                 file back or change `model ... from` to where it is",
                b.display()
            )),
            None => at(
                ". It needs the model that the run started from, and the program has no \
                 `model ... from FILE` to name it"
                    .into(),
            ),
        }
    }

    /// The params that the file `path` leaves out, from `base`, which
    /// [`Trainer::base_file`] gives. Their hash must be `hash`. `held` tells
    /// which params `path` has.
    pub(crate) fn open_rest(
        &self,
        base: &Path,
        path: &Path,
        only: &str,
        hash: &BaseHash,
        held: impl Fn(&str) -> bool,
    ) -> Result<Params, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let mut rest = self.open_from(base)?;
        rest.retain(|name| !held(name));
        let other = at(format!(
            "{only}. It was trained on other weights than those in {}. `model ... from` must \
             name the model that the run started from",
            base.display()
        ));
        self.base_hash(&mut rest, held, Some((hash, other.clone())))
            .map_err(|e| match e == other {
                true => e,
                false => at(format!(
                    "{e}: {only}, and the rest comes from {}",
                    base.display()
                )),
            })?;
        Ok(rest)
    }
}

#[cfg(test)]
mod tests {
    use super::places;

    #[test]
    fn places_reach_both_ends_of_a_tensor() {
        for len in [0, 1, 1024] {
            let p = places(len);
            assert_eq!((p.len(), p[0].clone()), (1, 0..len));
        }
        for len in [1025, 2048, 151_936 * 4096] {
            let p = places(len);
            assert_eq!((p.len(), p[0].start, p[15].end), (16, 0, len));
            assert!(p.iter().all(|r| r.len() == 64));
            let gaps: Vec<usize> = p.windows(2).map(|w| w[1].start - w[0].end).collect();
            assert!(gaps.iter().max().unwrap() - gaps.iter().min().unwrap() <= 1);
        }
        // The hash in the files that exist depends on these.
        assert_eq!(places(2048)[7..9], [925..989, 1058..1122]);
    }
}
