//! Learned files: a safetensors file with only the params that a run
//! trained, which runs together with the model the run started from.
//!
//! A fine-tune with `freeze` changes few of the model's values, so a
//! checkpoint mostly holds a copy of a file that is already there. A
//! learned file leaves those params out. Its metadata [`BASE_KEY`] holds a
//! hash of some values of each param it leaves out, so that it only loads
//! with the weights it was trained on. [`Trainer::open_from`] reads the
//! rest from the file of the program's `model ... from` clause.
//!
//! The tensors have the names of [`Trainer::write_safetensors`].

use crate::checkpoint::{Params, PieceOut, VOCAB_KEY, write_values};
use crate::native::Fnv;
use crate::safetensors::{SafeTensors, write_head};
use crate::{Saved, Trainer, io_message, write_file};
use std::fs::File;
use std::path::Path;

/// The metadata key of the hash of the params that a learned file leaves
/// out.
pub(crate) const BASE_KEY: &str = "frugl.base";

/// The first values of each tensor that the hash covers. A model has
/// hundreds of tensors, so a fine-tune of it differs in some of them, and
/// reading them takes no time next to reading the model.
const HASHED: usize = 64;

/// What a run saves to a learned file, as [`Trainer::learned`] finds it
/// before the run.
#[derive(Clone, PartialEq, Debug)]
pub struct Learned {
    /// The params that the file holds.
    pub params: Vec<String>,
    /// The hash of the others, or `None` if the file holds every param.
    base: Option<u64>,
}

/// Whether `a` and `b` are the same file, which exists.
fn same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

impl Trainer {
    /// What a run that starts from `from` saves to a learned file:
    /// every param but the frozen ones that `from` holds, which stay as
    /// they are there. Without `from` the run starts from no file, and the
    /// learned file holds every param.
    pub fn learned(&self, from: Option<&mut Params>) -> Result<Learned, String> {
        let held = from.as_ref().map_or(Vec::new(), |f| f.names());
        let kept = |p: &str| held.contains(&p) && self.frozen.iter().any(|f| f == p);
        let params: Vec<String> = (self.fwd.params.iter())
            .filter(|p| !kept(&p.name))
            .map(|p| p.name.clone())
            .collect();
        let base = match from {
            Some(from) if params.len() < self.fwd.params.len() => {
                Some(self.base_hash(from, &params)?)
            }
            _ => None,
        };
        Ok(Learned { params, base })
    }

    /// A hash of the first values of each tensor of the params of `base`
    /// that are not in `learned`. It is the same for any file that holds
    /// the same values. Fails if `base` lacks one of them.
    fn base_hash(&self, base: &mut Params, learned: &[String]) -> Result<u64, String> {
        let mut hash = Fnv::default();
        for p in &self.fwd.params {
            if learned.contains(&p.name) {
                continue;
            }
            let tensors = self.file_tensors(p).0.len();
            let values = (base.first_values(&p.name, tensors, HASHED)?)
                .ok_or_else(|| format!("no file holds param `{}`", p.name))?;
            hash.write(p.name.as_bytes());
            for v in values {
                hash.write(&v.to_bits().to_le_bytes());
            }
        }
        Ok(hash.0)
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
        let tensors = self.own_tensors();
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
            write_head(file, &meta, heads).map_err(io)?;
            // The tensors of a param follow each other, in the order of its
            // values.
            let params = kept.iter().map(|(p, _)| (&p.name[..], &p.ty.shape[..]));
            write_values(file, path, params, |i, out| values(&kept[i].0.name, out))
        })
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
        let params = self.named_params(&mut st);
        let params = params.map_err(|e| {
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
