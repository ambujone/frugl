//! What a run saves of its model, when while it goes on and whether that is
//! worth a file.

use crate::checkpoint::is_model;
use crate::{Base, Engine, Learned, RunOptions, Trainer, followed, io_message, new_beside};
use frugl_interp::{Env, Float};
use frugl_ir::{DType, Graph, Leaf, Persistent};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// What a run saves of its model.
#[derive(Clone, PartialEq, Debug)]
pub enum Saves {
    /// A checkpoint with every param.
    All,
    /// A checkpoint without the frozen params, which are in the model's file.
    On(Base),
    /// Only the params that trained.
    Learned(Learned),
}

/// Saves a run to `path` while it goes on, so that whatever ends its process
/// costs only the last steps. The run saves its last step itself.
#[derive(Clone, Copy)]
pub struct Keep<'a> {
    pub path: &'a Path,
    pub saves: &'a Saves,
    /// The time between two saves. It is longer if a save takes more than a
    /// twentieth of it, so that a slow disk does not slow the run down.
    pub every: Duration,
    /// Called before each save. Nothing is written after an error.
    pub before: &'a dyn Fn() -> Result<(), String>,
    /// Gets the step of each save and whether that worked. A run goes on
    /// after a save that failed.
    pub told: &'a dyn Fn(u64, Result<(), String>),
}

impl std::fmt::Debug for Keep<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Keep")
            .field("path", &self.path)
            .field("saves", &self.saves)
            .field("every", &self.every)
            .finish_non_exhaustive()
    }
}

/// Saves the state of a run every few steps, each to a file of its own.
#[derive(Clone, Copy)]
pub struct States<'a> {
    /// The steps between two states. The last step has one too.
    pub every: u64,
    pub saves: &'a Saves,
    /// The file for the state after a step.
    pub path: &'a dyn Fn(u64) -> PathBuf,
    /// Gets the step of each state and whether it was saved.
    pub told: &'a dyn Fn(u64, Result<(), String>),
}

impl std::fmt::Debug for States<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("States")
            .field("every", &self.every)
            .field("saves", &self.saves)
            .finish_non_exhaustive()
    }
}

/// Looks after the model of a run between its steps.
pub(crate) struct Keeper<'a> {
    keep: Option<Keep<'a>>,
    states: Option<States<'a>>,
    /// The steps before the run and its last one.
    done: u64,
    end: u64,
    last: Instant,
    wait: Duration,
}

impl<'a> Keeper<'a> {
    pub fn new(o: &RunOptions<'a>, done: u64) -> Keeper<'a> {
        Keeper {
            keep: o.keep,
            states: o.states,
            done,
            end: done + o.steps,
            last: Instant::now(),
            wait: o.keep.map_or(Duration::ZERO, |k| k.every),
        }
    }

    /// Whether the run ends after step `step`, which had this loss, because
    /// the params are NaN or infinite. Saves the run if it goes on and it is
    /// time. A step computes its loss before it writes the params, so the loss
    /// alone does not tell. While it is finite the run looks before a save and
    /// after its steps 1, 2, 4, 8 and so on.
    pub fn ends(&mut self, engine: &mut dyn Engine, step: u64, loss: f64) -> bool {
        let due = (self.keep).filter(|_| step < self.end && self.last.elapsed() >= self.wait);
        let state = (self.states).filter(|s| step == self.end || step.is_multiple_of(s.every));
        let look = due.is_some()
            || state.is_some()
            || !loss.is_finite()
            || (step - self.done).is_power_of_two();
        if look && engine.is_broken() {
            return true;
        }
        if let Some(s) = state {
            (s.told)(step, engine.write(s.saves, &(s.path)(step), step));
        }
        if let Some(k) = due {
            let start = Instant::now();
            let saved = (k.before)().and_then(|()| engine.write(k.saves, k.path, step));
            if saved.is_ok() {
                on_disk(k.path);
            }
            self.wait = k.every.max(start.elapsed() * 20);
            self.last = Instant::now();
            (k.told)(step, saved);
        }
        false
    }
}

/// Waits until the new file `path`, or the one that a link there names, and
/// its name are on the disk, since the run says that it can go on from there
/// after a power cut.
fn on_disk(path: &Path) {
    let path = &followed(path).unwrap_or_else(|_| path.to_path_buf());
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
    for p in [path, dir.unwrap_or(Path::new("."))] {
        // Windows does this only for a file that is open for writing.
        let file = File::options().read(true).write(cfg!(windows)).open(p);
        let _ = file.and_then(|f| f.sync_all());
    }
}

/// Why no run can save to `path`, found out before a run and not after hours
/// of it. A file that is there must be a model or empty, so that a slip never
/// writes over what no run made.
pub fn check_save(path: &Path) -> Result<(), String> {
    let shown = path.display();
    let io = |e: std::io::Error| format!("{shown}: {}", io_message(&e));
    match path.metadata() {
        // A device or a pipe.
        Ok(m) if !m.is_file() => return Ok(()),
        Ok(m) if m.len() > 0 => {
            let mut head = Vec::new();
            let file = File::open(path).map_err(io)?;
            file.take(9).read_to_end(&mut head).map_err(io)?;
            if !is_model(&head) {
                return Err(format!(
                    "{shown} is there already and is not a model, so frugl does not write over \
                     it. Save to another file, such as --save {}",
                    path.with_extension("ck").display()
                ));
            }
        }
        _ => {}
    }
    // The model goes to a new file first, next to the one that a link names.
    let file = followed(path).map_err(io)?;
    // Not the name of half a model, which a run that begins at the same time
    // would remove.
    (file.parent().map_or(Ok(()), std::fs::create_dir_all))
        .and_then(|()| new_beside(&file, ".try-"))
        .and_then(|(tmp, file)| {
            drop(file);
            std::fs::remove_file(tmp)
        })
        .map_err(|e| {
            format!(
                "cannot write to the folder of --save {shown}: {}. Name a file in another folder",
                io_message(&e)
            )
        })
}

/// The params that the updates of `g` write.
pub(crate) fn trained(g: &Graph) -> impl Iterator<Item = u32> {
    g.updates.iter().filter_map(|u| match u.target {
        Persistent::Param(p) => Some(p),
        Persistent::State(_) => None,
    })
}

/// Whether the `dtype` values in `bytes` are all finite. Those that are no
/// floats always are.
pub(crate) fn all_finite(bytes: &[u8], dtype: DType) -> bool {
    // An exponent of all ones is an infinity or a NaN. The largest value
    // without its sign tells, which compilers find with vectors.
    let below = |infinity: u16| {
        let values = bytes.as_chunks::<2>().0.iter();
        let max = values.fold(0, |m, b| m.max(u16::from_ne_bytes(*b) & 0x7fff));
        max < infinity
    };
    match dtype {
        DType::F32 => {
            let values = bytes.as_chunks::<4>().0.iter();
            let max = values.fold(0, |m, b| m.max(u32::from_ne_bytes(*b) & 0x7fff_ffff));
            max < 0x7f80_0000
        }
        DType::BF16 => below(0x7f80),
        DType::F16 => below(0x7c00),
        _ => true,
    }
}

impl Trainer {
    /// Writes what `saves` says of the params and optimizer state `env`
    /// after `step` steps to `path`.
    pub fn save_env<F: Float>(
        &self,
        env: Env<F>,
        saves: &Saves,
        path: &Path,
        step: u64,
    ) -> Result<(), String> {
        let ck = self.checkpoint(env, step)?;
        match saves {
            Saves::All => ck.write(path),
            Saves::On(base) => ck.write_on(base, path),
            Saves::Learned(l) => self.write_learned(&ck.params, l, path, step),
        }
    }

    /// Whether a param that trains is NaN or infinite in f32, as a file holds
    /// it. The optimizer state does not count, since an infinity there can
    /// leave the params as they should be.
    pub fn is_broken<F: Float>(&self, env: &Env<F>) -> bool {
        let bad = |g: &Graph| {
            trained(g).any(|p| {
                env.get(g, Leaf::Param(p))
                    .is_ok_and(|v| v.data.iter().any(|v| !(v.to_f64() as f32).is_finite()))
            })
        };
        bad(&self.step) || self.parts.iter().any(|p| bad(&p.graph))
    }

    /// The first optimizer state that is NaN or infinite. With AdamW
    /// the param that it belongs to learns no more.
    pub fn stuck<F: Float>(&self, env: &Env<F>) -> Option<&str> {
        let g = &self.step;
        let bad = |s: &usize| {
            env.get(g, Leaf::State(*s as u32))
                .is_ok_and(|v| v.data.iter().any(|v| !v.to_f64().is_finite()))
        };
        (0..g.states.len())
            .filter(|s| !crate::parts::is_carried(&g.states[*s]))
            .find(bad)
            .map(|s| &*g.states[s].name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Another run that begins at the same time removes what it takes for half
    /// a model. It must not find the file of the check, since Windows does not
    /// let go of a file that two remove.
    #[test]
    fn a_folder_can_be_checked_by_two_runs_at_once() {
        let dir = std::env::temp_dir().join(format!("frugl-check-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (save, done) = (dir.join("a.ck"), AtomicBool::new(false));
        let half = dir.join(format!("a.ck.tmp-{}", std::process::id()));
        let all = std::thread::scope(|s| {
            let other = s.spawn(|| {
                let mut found = 0;
                while !done.load(Ordering::Relaxed) {
                    found += u32::from(std::fs::remove_file(&half).is_ok());
                }
                found
            });
            let all: Result<Vec<()>, String> = (0..2000).map(|_| check_save(&save)).collect();
            done.store(true, Ordering::Relaxed);
            assert_eq!(other.join().unwrap(), 0);
            all
        });
        assert!(all.is_ok(), "{all:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn finds_nan_and_infinity_in_every_float_type() {
        let finite = |bits: &[u16], d| {
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_ne_bytes()).collect();
            all_finite(&bytes, d)
        };
        assert!(finite(&[0, 0xff7f, 0x7f7f], DType::BF16));
        assert!(!finite(&[0, 0xff80, 0], DType::BF16));
        assert!(finite(&[0xfbff, 0x7bff], DType::F16));
        assert!(!finite(&[0x7c01, 0], DType::F16));
        for (v, want) in [
            (f32::MIN, true),
            (f32::NAN, false),
            (f32::NEG_INFINITY, false),
        ] {
            let bytes = [1f32, v, 0.0].map(f32::to_ne_bytes).concat();
            assert_eq!(all_finite(&bytes, DType::F32), want, "{v}");
        }
        assert!(all_finite(&[0xff; 8], DType::I32));
    }
}
