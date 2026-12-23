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
//! its text model in the whole model. Either names load with either model,
//! and so do LoRA params under the program's own names.

use crate::checkpoint::{Params, PieceOut, VOCAB_KEY, write_values};
use crate::hf::{text_name, whole_name};
use crate::json::quote;
use crate::lora::{Part, Update, updates};
use crate::native::Fnv;
use crate::safetensors::{SafeTensors, write_head};
use crate::{Saved, Trainer, io_message, write_file};
use frugl_ir::DType;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

/// The metadata key of the hash of the params that a learned file leaves
/// out.
pub(crate) const BASE_KEY: &str = "frugl.base";

/// The number of places in a tensor whose values the hash covers, and the
/// number of values at each. Files hold the hash, so a change of either
/// makes the files that exist useless.
const PLACES: usize = 16;
const AT_PLACE: usize = 64;

/// What PEFT puts before the name of the module that an update adapts.
const PEFT_PREFIX: &str = "base_model.model.";
const PEFT_FILE: &str = "adapter_model.safetensors";
const PEFT_CONFIG: &str = "adapter_config.json";

/// What a run saves to a learned file, as [`Trainer::learned`] finds it
/// before the run.
#[derive(Clone, PartialEq, Debug)]
pub struct Learned {
    /// The params that the file holds.
    pub params: Vec<String>,
    /// The hash of the others, or `None` if the file holds every param.
    base: Option<u64>,
    /// Whether the run starts from a multimodal model's file.
    multimodal: bool,
    /// The `adapter_config.json` of a file saved as PEFT names it.
    config: Option<String>,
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

/// Whether `a` and `b` are the same file, which exists.
fn same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

impl Trainer {
    /// What a run that starts from `from` saves to the learned file `path`:
    /// every param but the frozen ones that `from` holds, which stay as
    /// they are there. Without `from` the run starts from no file, and the
    /// learned file holds every param. A run that resumes a checkpoint may
    /// have other frozen values than the file of `model ... from`, so it
    /// cannot leave them out.
    pub fn learned(&self, path: &Path, from: Option<&mut Params>) -> Result<Learned, String> {
        let shown = path.display();
        if self.base.as_ref().is_some_and(|b| same_file(b, path)) {
            return Err(format!(
                "{shown} is the model that the program starts from, so save to another file"
            ));
        }
        if let (None, Some(base), false) = (&from, &self.base, self.frozen.is_empty()) {
            return Err(format!(
                "a run that resumes a checkpoint cannot save only what it trained: its frozen \
                 params may not be those of {}. Save to a name that does not end in \
                 .safetensors, such as {}",
                base.display(),
                path.with_extension("ck").display()
            ));
        }
        let held = from.as_ref().map_or(Vec::new(), |f| f.names());
        let kept = |p: &str| held.contains(&p) && self.frozen.iter().any(|f| f == p);
        let params: Vec<String> = (self.fwd.params.iter())
            .filter(|p| !kept(&p.name))
            .map(|p| p.name.clone())
            .collect();
        let multimodal = from.as_ref().is_some_and(|f| f.multimodal);
        let base = match from {
            Some(from) if params.len() < self.fwd.params.len() => {
                Some(self.base_hash(from, &params)?)
            }
            _ => None,
        };
        let config = match path.file_name().is_some_and(|f| f == PEFT_FILE) {
            true => Some(self.peft_config(&params, multimodal).ok_or_else(|| {
                format!(
                    "{shown}: PEFT reads a file of this name as a LoRA adapter, but the program \
                     does not train only LoRA of one rank and scale on weights that `from` \
                     names. Save to another name, such as {}",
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
        })
    }

    /// A hash of the values at the [`places`] of each tensor of the params
    /// of `base` that are not in `learned`. It is the same for any file
    /// that holds the same values. Fails if `base` lacks one of the params.
    fn base_hash(&self, base: &mut Params, learned: &[String]) -> Result<u64, String> {
        let mut hash = Fnv::default();
        for p in &self.fwd.params {
            if learned.contains(&p.name) {
                continue;
            }
            let tensors = self.file_tensors(p).0.len();
            let values = (base.values_at_places(&p.name, tensors)?)
                .ok_or_else(|| format!("no file holds param `{}`", p.name))?;
            hash.write(p.name.as_bytes());
            for v in values {
                hash.write(&v.to_bits().to_le_bytes());
            }
        }
        Ok(hash.0)
    }

    /// The names and shape of the tensors of each root param in a learned
    /// file: those that PEFT gives the params of a LoRA update of a weight
    /// that the program names with `from`, and otherwise those of
    /// [`Trainer::file_tensors`]. `multimodal` gives PEFT's names for the
    /// model that has this one as its text model.
    fn learned_tensors(&self, multimodal: bool) -> Vec<(Vec<String>, Vec<usize>)> {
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
        if mine.len() != n {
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
    /// all LoRA params under PEFT's names and share a rank and a scale.
    fn peft_config(&self, params: &[String], multimodal: bool) -> Option<String> {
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
        // PEFT multiplies the update by lora_alpha / r.
        Some(format!(
            "{{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \
             \"base_model_name_or_path\": null,\n  \"r\": {r},\n  \"lora_alpha\": {},\n  \
             \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"inference_mode\": true,\n  \
             \"target_modules\": {targets}\n}}\n",
            scale * r as f64
        ))
    }

    /// Writes the params of `params` that `learned` names to the learned
    /// file `path`.
    pub fn write_learned(
        &self,
        params: &[Saved],
        learned: &Learned,
        path: &Path,
    ) -> Result<(), String> {
        self.write_learned_pieces(learned, path, |name, out| {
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
        mut values: impl FnMut(&str, &mut PieceOut) -> Result<(), String>,
    ) -> Result<(), String> {
        // A file with every param is a plain model file, as `frugl export`
        // writes it.
        let tensors = match learned.base {
            Some(_) => self.learned_tensors(learned.multimodal),
            None => self.own_tensors(),
        };
        let kept: Vec<_> = (self.fwd.params.iter().zip(&tensors))
            .filter(|(p, _)| learned.params.contains(&p.name))
            .collect();
        let heads = (kept.iter())
            .flat_map(|(_, (names, shape))| names.iter().map(|n| (n.as_str(), shape.as_slice())));
        let (vocab, base) = (self.vocab_meta(), learned.base.map(|h| format!("{h:016x}")));
        let mut meta = vec![("format", "pt")];
        meta.extend(vocab.as_deref().map(|v| (VOCAB_KEY, v)));
        meta.extend(base.as_deref().map(|h| (BASE_KEY, h)));
        let io = |e: std::io::Error| format!("{}: {}", path.display(), io_message(&e));
        write_file(path, |file| {
            write_head(file, &meta, DType::F32, heads).map_err(io)?;
            // The tensors of a param follow each other, in the order of its
            // values.
            let params = kept.iter().map(|(p, _)| (&p.name[..], &p.ty.shape[..]));
            write_values(file, path, params, |i, out| values(&kept[i].0.name, out))
        })?;
        if let Some(config) = &learned.config {
            let path = path.with_file_name(PEFT_CONFIG);
            write_file(&path, |file| {
                std::io::Write::write_all(file, config.as_bytes())
                    .map_err(|e| format!("{}: {}", path.display(), io_message(&e)))
            })?;
        }
        Ok(())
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
        let base = match &self.base {
            Some(b) if same_file(b, path) => {
                return Err(at(format!(
                    "{ONLY}, so no model can start from it. `model ... from` must name the \
                     model that the run started from"
                )));
            }
            Some(b) if b.exists() => b,
            Some(b) => {
                return Err(at(format!(
                    "{ONLY}. It needs the model that the run started from, but there is no {}",
                    b.display()
                )));
            }
            None => {
                return Err(at(format!(
                    "{ONLY}. It needs the model that the run started from, and the program \
                     has no `model ... from FILE` to name it"
                )));
            }
        };
        self.check_vocab(&st).map_err(at)?;
        for t in &mut st.tensors {
            let module = t.name.strip_prefix(PEFT_PREFIX).and_then(text_name);
            if let Some(module) = module.filter(|_| !self.names_multimodal()) {
                t.name = format!("{PEFT_PREFIX}{module}");
            }
        }
        // frugl up to 0.5.13 gave LoRA params the program's own names where
        // it found no PEFT names for them, as next to a reference model.
        let peft = st.tensors.iter().any(|t| t.name.starts_with(PEFT_PREFIX));
        let tensors = match peft {
            true => self.learned_tensors(false),
            false => self.own_tensors(),
        };
        let params = self.named_params(&mut st, &tensors).map_err(|e| {
            at(format!(
                "{e}. Load the file with the program that trained it: {ONLY}"
            ))
        })?;
        let mut learned = Params::in_file(st, params).map_err(at)?;
        let names: Vec<String> = learned.names().into_iter().map(String::from).collect();
        let mut rest = self.open_from(base)?;
        rest.retain(|name| !names.iter().any(|n| n == name));
        let found = self.base_hash(&mut rest, &names).map_err(|e| {
            at(format!(
                "{e}: {ONLY}, and the rest comes from {}",
                base.display()
            ))
        })?;
        if format!("{found:016x}") != hash {
            return Err(at(format!(
                "{ONLY}. It was trained on other weights than those in {}",
                base.display()
            )));
        }
        learned.append(rest);
        Ok(learned)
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
