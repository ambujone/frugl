//! The rounded weights of a large model, kept in the cache directory.
//!
//! A start reads the files of a model and rounds its weights to q4 or q8. The
//! first start keeps what it rounded, and the next ones read only that: 20 GB
//! for Qwen4-35B-A3B in q4 in place of 38 GB of FP8. The name of a kept file
//! is a hash of what it was made from, so a file never changes: programs that
//! write the same one at once write the same bytes. Its last bytes are
//! [`WHOLE`], which are written once the disk has all others.

use crate::checkpoint::Params;
use crate::native::{Fnv, default_cache, in_parallel, prune};
use crate::{HOME, io_message, sys};
use frugl_sched::KernelProgram;
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Write};
use std::path::{Path, PathBuf};

/// The least bytes of weights that are kept. A smaller model starts in a few
/// seconds without.
const LEAST: u64 = if cfg!(test) { 1 } else { 4 << 30 };

/// The most models that a cache directory keeps, those used last.
const MODELS: usize = 2;

/// The bytes that one thread reads at once.
const TASK: usize = 8 << 20;

const PREFIX: &str = "weights-";
const EXT: &str = ".bin";
const WHOLE: &[u8; 8] = b"complete";

/// The start of a key. Another version or build of frugl can round in another
/// way. `None` if the system does not say which build this is, as after an
/// update while it runs.
pub(crate) fn key() -> Option<Fnv> {
    let about = std::env::current_exe().and_then(std::fs::metadata).ok()?;
    let mut key = Fnv::default();
    key.write(env!("CARGO_PKG_VERSION").as_bytes());
    key.write(format!("{} {:?}", about.len(), about.modified().ok()?).as_bytes());
    Some(key)
}

/// A file for the weights of a model.
pub(crate) struct Kept {
    path: PathBuf,
    bytes: u64,
}

impl Kept {
    /// The file in `dir` for `bytes` bytes of weights made from what `key`
    /// says, `read` bytes of files. `None` if it would not save a third of the
    /// reading.
    pub(crate) fn new(dir: &Path, key: u64, bytes: u64, read: u64) -> Option<Kept> {
        (bytes >= LEAST && bytes <= read / 3 * 2).then(|| Kept {
            path: dir.join(format!("{PREFIX}{key:016x}{EXT}")),
            bytes,
        })
    }

    /// Fills `parts` with the weights. False if there is no whole file.
    pub(crate) fn read(&self, parts: Vec<&mut [u8]>) -> bool {
        let Ok(file) = File::open(&self.path) else {
            return false;
        };
        let size = file.metadata().map_or(0, |about| about.len());
        let mut end = [0; WHOLE.len()];
        if size != self.bytes + end.len() as u64
            || sys::read_exact_at(&file, &mut end, self.bytes).is_err()
            || end != *WHOLE
        {
            return false;
        }
        // Marked as used, so that pruning keeps it longer.
        sys::touch(&self.path);
        let mut at = 0;
        let tasks = parts.into_iter().flat_map(|p| p.chunks_mut(TASK));
        let tasks = tasks.map(|out| {
            at += out.len() as u64;
            (at - out.len() as u64, out)
        });
        let failed = std::sync::atomic::AtomicBool::new(false);
        in_parallel(tasks, |(at, out)| {
            if sys::read_exact_at(&file, out, at).is_err() {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        !failed.into_inner()
    }

    /// Keeps `parts`, the weights, and tells the user where they are. A disk
    /// without room for them twice gets none, so that this never fills it.
    pub(crate) fn write(&self, parts: Vec<&mut [u8]>) {
        if let Err(e) = self.try_write(parts) {
            let _ = std::fs::remove_file(&self.path);
            let free = match e.kind() {
                ErrorKind::StorageFull => format!(
                    ". Free {:.0} GB of that disk to keep them",
                    (self.bytes as f64 / 5e8).ceil()
                ),
                _ => String::new(),
            };
            let _ = crate::tell(&format!(
                "note: {} cannot hold the rounded weights ({}), so the next start rounds them \
                 again{free}",
                self.path.display(),
                io_message(&e),
            ));
        }
    }

    fn try_write(&self, parts: Vec<&mut [u8]>) -> std::io::Result<()> {
        let dir = self.path.parent().unwrap_or(Path::new("."));
        frugl_codegen_c::create_private_dir_all(dir)?;
        // The file itself may be there, cut short.
        let there = std::fs::metadata(&self.path).map_or(0, |about| about.len());
        if sys::free_bytes(dir).is_some_and(|free| free + there < 2 * self.bytes) {
            return Err(Error::new(ErrorKind::StorageFull, "too little free space"));
        }
        // Before the write, which takes minutes on a slow disk.
        let _ = crate::tell(&format!(
            "keeping the rounded weights in {} ({:.1} GB) for a faster next start. You can \
             delete the file at any time...",
            self.path.display(),
            self.bytes as f64 / 1e9
        ));
        // Not cut to nothing, since another program may write the same bytes.
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.path)?;
        for part in parts {
            file.write_all(part)?;
        }
        file.sync_all()?;
        file.write_all(WHOLE)?;
        prune(dir, PREFIX, EXT, MODELS);
        Ok(())
    }
}
/// The values at the [`crate::learned::places`] of a tensor, by its param and
/// where it starts there.
pub(crate) type Seen = HashMap<(String, usize), Vec<f32>>;

/// The weights on the disk of a run whose model downloads one file at a time.
/// They stay until a run has done all its steps, so that one that stopped does
/// not download them again. A list next to them has a line for each file of the
/// model that is stored: its name and, for each of its tensors, the param,
/// where it starts there and its [`Seen`] values.
pub(crate) struct OnDisk {
    weights: PathBuf,
    list: PathBuf,
    /// The params that lie there.
    params: HashSet<String>,
    files: HashMap<String, Seen>,
}

impl OnDisk {
    /// Those of the step `p`, which has weights of the files of `from` on the disk,
    /// `bytes` bytes in the places that `layout` is a hash of. Another budget or
    /// `--matmul` often gives the same. `None` if the files are all here, if some
    /// of these weights come from elsewhere, such as an adapter, or if [`key`]
    /// gives none.
    pub(crate) fn of(
        from: &Params,
        layout: u64,
        bytes: u64,
        p: &KernelProgram,
    ) -> Result<Option<OnDisk>, String> {
        let (Some(model), Some(mut key)) = (from.model(), key()) else {
            return Ok(None);
        };
        let dir = default_cache()
            .ok_or_else(|| format!("set {HOME} or XDG_CACHE_HOME to a folder for the weights"))?;
        key.write(format!("{model} {layout:x}").as_bytes());
        let lie = || p.host[p.host.len() - p.disk..].iter().map(|&b| p.buffer(b));
        // Two runs with the same name for the file must write the same values.
        if !lie().all(|b| from.comes(&b.name, b.dtype, &mut key)) {
            return Ok(None);
        }
        let path = |ext| dir.join(format!("{STORED}{:016x}.{ext}", key.0));
        let (weights, list) = (path("weights"), path("list"));
        let files = stored(&weights, &list, bytes)
            .map_err(|e| format!("{}: {}", list.display(), io_message(&e)))?;
        Ok(Some(OnDisk {
            weights,
            list,
            params: lie().map(|b| b.name.clone()).collect(),
            files,
        }))
    }

    /// Passes the open file for the weights to `lay`, which gives it `bytes`
    /// bytes. If the disk has no room for them and would without the weights of
    /// other models, those go.
    pub(crate) fn lay(
        &self,
        bytes: u64,
        mut lay: impl FnMut(std::io::Result<File>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let mut to = OpenOptions::new();
        to.read(true).write(true).create(true).truncate(false);
        let done = lay(to.open(&self.weights));
        let Some(e) = done.as_ref().err().filter(|_| self.files.is_empty()) else {
            return done;
        };
        self.delete();
        if e.kind() != ErrorKind::StorageFull {
            return done;
        }
        let dir = self.weights.parent().unwrap_or(Path::new("."));
        let held = kept_bytes(dir);
        if held == 0 || sys::free_bytes(dir).is_none_or(|free| free + held < bytes) {
            return done;
        }
        for path in kept(dir) {
            std::fs::remove_file(path)?;
        }
        let done = lay(to.open(&self.weights));
        if done.is_err() {
            self.delete();
        }
        done
    }

    /// Whether param `name` lies there.
    pub(crate) fn holds(&self, name: &str) -> bool {
        self.params.contains(name)
    }

    /// What `file` gave, if it is stored.
    pub(crate) fn get(&self, file: &str) -> Option<&Seen> {
        self.files.get(file)
    }

    /// The files that are stored.
    pub(crate) fn count(&self) -> usize {
        self.files.len()
    }

    pub(crate) fn path(&self) -> &Path {
        &self.weights
    }

    /// Adds `file`, whose tensors all lie there now, with what it gave.
    pub(crate) fn add(&mut self, file: &str, seen: Seen) {
        let mut line = file.to_string();
        for ((name, start), values) in &seen {
            let values: String = (values.iter().map(|v| format!("{:08x}", v.to_bits()))).collect();
            line += &format!("\t{name}\t{start}\t{values}");
        }
        line.push('\n');
        let write = || {
            let mut list = OpenOptions::new();
            // The first line of a new list replaces an old one.
            let list = list.create(true).write(true);
            let mut list = match self.files.is_empty() {
                true => list.truncate(true).open(&self.list)?,
                false => list.truncate(false).append(true).open(&self.list)?,
            };
            list.write_all(line.as_bytes())?;
            list.sync_all()
        };
        if let Err(e) = write() {
            let _ = crate::tell(&format!(
                "note: {}: {}. If this run stops, the next one downloads {file} again",
                self.list.display(),
                io_message(&e)
            ));
        }
        self.files.insert(file.to_string(), seen);
    }

    /// Deletes both files. A step that runs keeps its weights. On Windows they go
    /// when the file that this gives closes, which must be after that step.
    pub(crate) fn remove(self) -> Option<File> {
        let _ = std::fs::remove_file(&self.list);
        sys::open_unnamed(OpenOptions::new().read(true), &self.weights).ok()
    }

    fn delete(&self) {
        let _ = std::fs::remove_file(&self.list);
        let _ = std::fs::remove_file(&self.weights);
    }
}

/// The start of the names of what [`OnDisk`] keeps.
const STORED: &str = "disk-";

/// What [`OnDisk`] keeps in `dir`.
fn kept(dir: &Path) -> impl Iterator<Item = PathBuf> {
    let all = std::fs::read_dir(dir).into_iter().flatten();
    all.filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| (p.file_name().and_then(|n| n.to_str())).is_some_and(|n| n.starts_with(STORED)))
}

/// The bytes of the weights in the cache folder `dir` that runs left there when
/// they stopped. A run goes on with its own and has the room of all others.
pub fn kept_bytes(dir: &Path) -> u64 {
    let sizes = kept(dir).filter_map(|p| Some(p.metadata().ok()?.len()));
    sizes.sum()
}

/// The files that `list` names, whose weights lie in the file `weights` of `bytes`
/// bytes. What it says without a whole last line or without all of the weights is
/// not true and goes.
fn stored(weights: &Path, list: &Path, bytes: u64) -> std::io::Result<HashMap<String, Seen>> {
    if !(weights.metadata()).is_ok_and(|about| about.is_file() && about.len() == bytes) {
        if list.is_file() {
            std::fs::remove_file(list)?;
        }
        return Ok(HashMap::new());
    }
    let text = std::fs::read_to_string(list).unwrap_or_default();
    // Something may have ended a run while it wrote the last line.
    let whole = text.rfind('\n').map_or(0, |end| end + 1);
    if whole < text.len() {
        let list = OpenOptions::new().write(true).open(list)?;
        list.set_len(whole as u64)?;
    }
    Ok(text[..whole].lines().filter_map(parse).collect())
}

/// A line of the list of [`OnDisk`].
fn parse(line: &str) -> Option<(String, Seen)> {
    let mut words = line.split('\t');
    let file = words.next()?.to_string();
    let mut seen = Seen::new();
    while let Some(name) = words.next() {
        let start = words.next()?.parse().ok()?;
        let hex = words.next()?.as_bytes().chunks(8);
        let bits = hex.map(|h| u32::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok());
        let values = bits.map(|b| b.map(f32::from_bits)).collect::<Option<_>>()?;
        seen.insert((name.to_string(), start), values);
    }
    Some((file, seen))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weights of other models go only for room, and only if that is enough.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn stored_weights_go_only_if_that_makes_room() {
        let dir = std::env::temp_dir().join(format!("frugl-others-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |name: &str| dir.join(format!("{STORED}{name}"));
        let mine = OnDisk {
            weights: path("1.weights"),
            list: path("1.list"),
            params: HashSet::new(),
            files: HashMap::new(),
        };
        let others = [path("2.weights"), path("2.list")];
        others.iter().for_each(|p| std::fs::write(p, [1]).unwrap());
        // Fails with `kind` while the others are there.
        let lay = |bytes, kind: ErrorKind| {
            mine.lay(bytes, |file| {
                file?;
                match others[0].exists() {
                    true => Err(kind.into()),
                    false => Ok(()),
                }
            })
            .map_err(|e| e.kind())
        };
        for (bytes, kind) in [
            (1, ErrorKind::PermissionDenied),
            (u64::MAX, ErrorKind::StorageFull),
        ] {
            assert_eq!(lay(bytes, kind), Err(kind));
            assert!(others.iter().all(|p| p.exists()) && !mine.weights.exists());
        }
        assert_eq!(lay(1, ErrorKind::StorageFull), Ok(()));
        assert!(!others.iter().any(|p| p.exists()) && mine.weights.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What a run stored goes when the run has done its steps, also where the
    /// system deletes no file that a mapping holds.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    fn stored_weights_go_after_the_step_that_maps_them() {
        let dir = std::env::temp_dir().join(format!("frugl-mapped-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stored = OnDisk {
            weights: dir.join("a.weights"),
            list: dir.join("a.list"),
            params: HashSet::new(),
            files: HashMap::new(),
        };
        std::fs::write(&stored.list, []).unwrap();
        let bytes = 1 << 18;
        let ptr = sys::map(bytes, true);
        let mut held = None;
        let lay = |file: std::io::Result<File>| {
            let file = file?;
            // SAFETY: these are all pages of a new mapping, which nothing uses.
            unsafe { sys::lay_on_disk(ptr, bytes, &file) }?;
            held = Some(file);
            Ok(())
        };
        stored.lay(bytes as u64, lay).unwrap();
        // SAFETY: the mapping has this byte and nothing else uses it.
        unsafe { ptr.write(1) };
        held = stored.remove();
        // SAFETY: as above. Nothing uses the mapping after this.
        unsafe {
            assert_eq!(ptr.read(), 1);
            sys::unmap(ptr, bytes);
        }
        drop(held);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A list whose last line is cut goes on after the line before, and one
    /// without its weights goes.
    #[test]
    fn a_list_of_stored_files_says_only_what_is_true() {
        let dir = std::env::temp_dir().join(format!("frugl-list-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (weights, list) = (dir.join("a.weights"), dir.join("a.list"));
        let names = || {
            let mut files: Vec<_> = stored(&weights, &list, 1).unwrap().into_keys().collect();
            files.sort();
            files
        };
        std::fs::write(&weights, [1]).unwrap();
        std::fs::write(&list, "one\tw\t0\t3f800000\ntwo\tw\t1\t3f8").unwrap();
        assert_eq!(names(), ["one"]);
        let mut more = OpenOptions::new().append(true).open(&list).unwrap();
        std::io::Write::write_all(&mut more, b"three\n").unwrap();
        assert_eq!(names(), ["one", "three"]);
        // Weights that were cut short, or are gone, end the list.
        std::fs::write(&weights, []).unwrap();
        assert!(names().is_empty() && !list.exists());
        std::fs::write(&list, "one\n").unwrap();
        std::fs::remove_file(&weights).unwrap();
        assert!(names().is_empty() && !list.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
