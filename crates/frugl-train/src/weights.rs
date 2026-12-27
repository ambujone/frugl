//! The rounded weights of a large model, kept in the cache directory.
//!
//! A start reads the files of a model and rounds its weights to q4 or q8. The
//! first start keeps what it rounded, and the next ones read only that: 20 GB
//! for Qwen4-35B-A3B in q4 in place of 38 GB of FP8. The name of a kept file
//! is a hash of what it was made from, so a file never changes: programs that
//! write the same one at once write the same bytes. Its last bytes are
//! [`WHOLE`], which are written once the disk has all others.

use crate::native::{Fnv, in_parallel, prune};
use crate::{io_message, sys};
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
