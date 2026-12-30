//! Compiled CUDA kernels in the cache directory, for a changed model to use
//! again.
//!
//! Most edits of a model leave most of its kernels as they were, but the
//! code that launches them always changes. So a library that is not in the
//! cache takes from there the kernels that an earlier one compiled. A
//! kernel's name is a hash of its text (see
//! [`frugl_codegen_cuda::kernels`]).
//!
//! `nvcc` takes longer to start than to compile a kernel, so the kernels
//! that the cache does not have compile together, in batches. The cache
//! keeps each batch as one piece, a file named
//! `kernels-<toolkit>-<names>`, where the first hash covers all that a
//! kernel's code depends on besides its text. The file holds a checksum of
//! the rest, a line with the names of the kernels and the bytes from the
//! compiler, which only the driver of the GPU looks into. [`find`] and
//! [`keep`] do not care what compiled them.

use crate::native::{Fnv, jobs, prune};
use crate::sys;
use std::io;
use std::path::{Path, PathBuf};

/// The most pieces a cache directory keeps. Keeping another removes the
/// ones used least recently.
const KEEP: usize = 64;

/// The most bytes of C in a batch, about.
const BATCH_BYTES: usize = 128 << 10;

/// The bytes of C in a batch if cores would idle without it. A smaller one
/// takes as long as the headers that each batch reads.
const SMALL_BATCH_BYTES: usize = 32 << 10;

/// The environment variables with which a user gives `nvcc` flags and its
/// host compiler.
pub(crate) const NVCC_VARS: [&str; 3] = ["NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN"];

/// Stands for the kernels of `frugl_cuda.h` in the names of a batch.
const HEADER: &str = "frugl_cuda.h";

/// These take as long to compile as about so many bytes of others.
const HEADER_BYTES: usize = 16 << 10;

/// The kernels of a library as files `<name>.fatbin` in the directory it
/// compiles in.
pub(crate) struct Pieces {
    /// A hash of what the code of all kernels depends on.
    toolkit: u64,
    /// The names of the kernels in each batch to compile.
    new: Vec<(String, Vec<String>)>,
}

impl Pieces {
    /// Writes to `dir` the pieces that the directory `cache` has for the
    /// kernels of the `.cu` files among `files`, a `<name>.cu` for each of
    /// [`Pieces::new_names`] and the `kernels.c` that links them all.
    /// `version` is what the compiler says of itself.
    pub(crate) fn write(
        dir: &Path,
        cache: Option<&Path>,
        files: &[(String, String)],
        version: &[u8],
    ) -> io::Result<Pieces> {
        let mut toolkit = Fnv::default();
        toolkit.write(version);
        toolkit.write(frugl_codegen_cuda::halves("")[0].as_bytes());
        for var in NVCC_VARS {
            toolkit.write(std::env::var_os(var).unwrap_or_default().as_encoded_bytes());
        }
        let headers = [HEADER, "frugl_rt.h"];
        for (_, text) in files.iter().filter(|f| headers.contains(&f.0.as_str())) {
            toolkit.write(text.as_bytes());
        }
        let toolkit = toolkit.0;
        let mut kernels = vec![(HEADER, "")];
        for (_, text) in files.iter().filter(|(name, _)| name.ends_with(".cu")) {
            kernels.extend(frugl_codegen_cuda::kernels(text));
        }
        let mut seen = std::collections::HashSet::new();
        kernels.retain(|(name, _)| seen.insert(*name));

        let mut missing: Vec<_> = kernels.iter().map(|k| k.0).collect();
        let found = cache.map_or(Vec::new(), |c| find(c, toolkit, &mut missing));
        kernels.retain(|(name, _)| missing.contains(name));
        let mut names = Vec::new();
        for (i, code) in found.iter().enumerate() {
            names.push(format!("kept{i}"));
            std::fs::write(dir.join(format!("kept{i}.fatbin")), code)?;
        }
        let mut new = Vec::new();
        for (i, batch) in batches(&kernels, jobs()).into_iter().enumerate() {
            let header = batch.iter().any(|k| k.0 == HEADER);
            let text = frugl_codegen_cuda::kernels_file(batch.iter().map(|k| k.1), header);
            std::fs::write(dir.join(format!("new{i}.cu")), text)?;
            new.push((
                format!("new{i}"),
                batch.iter().map(|k| k.0.to_string()).collect(),
            ));
        }
        let all = names.iter().chain(new.iter().map(|b| &b.0));
        let link = frugl_codegen_cuda::link_kernels(all.map(String::as_str));
        std::fs::write(dir.join("kernels.c"), link)?;
        Ok(Pieces { toolkit, new })
    }

    /// The names of the `.cu` files in the directory whose kernels have to
    /// compile.
    pub(crate) fn new_names(&self) -> impl Iterator<Item = &str> {
        self.new.iter().map(|b| b.0.as_str())
    }

    /// Keeps the pieces that were compiled in `dir` in the directory
    /// `cache`. A piece that cannot be kept compiles again next time.
    pub(crate) fn keep(&self, dir: &Path, cache: &Path) {
        for (name, kernels) in &self.new {
            if let Ok(code) = std::fs::read(dir.join(format!("{name}.fatbin"))) {
                let _ = keep(cache, self.toolkit, kernels, &code);
            }
        }
        prune(cache, "kernels-", "", KEEP);
    }
}

/// Splits `kernels`, each a name and a text, into batches of about equal
/// size for `jobs` compilers at once: one for each if that leaves
/// [`SMALL_BATCH_BYTES`] and more if [`BATCH_BYTES`] asks for it.
fn batches<'a>(kernels: &[(&'a str, &'a str)], jobs: usize) -> Vec<Vec<(&'a str, &'a str)>> {
    let size = |k: &(&str, &str)| match k.0 {
        HEADER => HEADER_BYTES,
        _ => k.1.len(),
    };
    let bytes: usize = kernels.iter().map(size).sum();
    let small = bytes.div_ceil(SMALL_BATCH_BYTES).min(jobs);
    let mut out = vec![Vec::new(); bytes.div_ceil(BATCH_BYTES).max(small).max(1)];
    let mut before = 0;
    for &k in kernels {
        let i = before * out.len() / bytes;
        out[i].push(k);
        before += size(&k);
    }
    out.retain(|b| !b.is_empty());
    out
}

/// The hash of a piece's names and code.
pub(crate) fn checksum(rest: &[u8]) -> [u8; 8] {
    let mut sum = Fnv::default();
    sum.write(rest);
    sum.0.to_le_bytes()
}

/// The code of pieces in `cache` that together hold as many of the kernels
/// `missing` as it has, and removes those from `missing`. A damaged piece
/// is removed from the cache and never used.
fn find(cache: &Path, toolkit: u64, missing: &mut Vec<&str>) -> Vec<Vec<u8>> {
    let prefix = format!("kernels-{toolkit:016x}-");
    let ours = |p: &PathBuf| {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        name.starts_with(&prefix) && !name.contains(".part")
    };
    let entries = std::fs::read_dir(cache).into_iter().flatten().flatten();
    let mut paths: Vec<_> = entries.map(|e| e.path()).filter(ours).collect();
    paths.sort();
    let mut pieces = Vec::new();
    for path in paths {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let names = bytes.get(8..).unwrap_or_default();
        let end = names.iter().position(|&b| b == b'\n');
        let names = String::from_utf8_lossy(&names[..end.unwrap_or(0)]).into_owned();
        pieces.push((path, names, bytes));
    }
    let mut found = Vec::new();
    loop {
        // The piece with the most of them first, so that few are loaded.
        let holds = |names: &str| {
            let holds = names.split(' ').filter(|n| missing.contains(n));
            holds.count()
        };
        let best = (0..pieces.len()).max_by_key(|&i| holds(&pieces[i].1));
        let Some(best) = best.filter(|&i| holds(&pieces[i].1) > 0) else {
            return found;
        };
        let (path, names, bytes) = pieces.swap_remove(best);
        if checksum(&bytes[8..]) != bytes[..8] {
            let _ = std::fs::remove_file(path);
            continue;
        }
        missing.retain(|m| names.split(' ').all(|n| n != *m));
        sys::touch(&path);
        found.push(bytes[8 + names.len() + 1..].to_vec());
    }
}

/// Keeps `code`, which holds the kernels `names`, in the directory `cache`.
fn keep(cache: &Path, toolkit: u64, names: &[String], code: &[u8]) -> io::Result<()> {
    let names = names.join(" ");
    let rest = [names.as_bytes(), b"\n", code].concat();
    let mut hash = Fnv::default();
    hash.write(names.as_bytes());
    let path = cache.join(format!("kernels-{toolkit:016x}-{:016x}", hash.0));
    put(&path, &[&checksum(&rest)[..], &rest].concat())
}

/// Writes the file `path` of a cache directory, which this makes if needed.
pub(crate) fn put(path: &Path, bytes: &[u8]) -> io::Result<()> {
    frugl_codegen_c::create_private_dir_all(path.parent().unwrap())?;
    // Another process never sees a file that is not complete.
    let part = path.with_extension(format!("part{}", std::process::id()));
    let kept = std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, path));
    if kept.is_err() {
        // A full disk does not keep half a piece.
        let _ = std::fs::remove_file(&part);
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_codegen_c::new_temp_dir;

    fn names(s: &str) -> Vec<String> {
        s.split(' ').map(String::from).collect()
    }

    /// What `find` gives for the kernels `want`, and what it misses.
    fn found(cache: &Path, toolkit: u64, want: &str) -> (Vec<Vec<u8>>, String) {
        let mut missing = want.split(' ').collect();
        let found = find(cache, toolkit, &mut missing);
        (found, missing.join(" "))
    }

    #[test]
    fn a_kernel_is_found_by_its_name_and_toolkit() {
        let dir = new_temp_dir("test").unwrap();
        keep(&dir, 1, &names("a b c"), b"abc\n\xff").unwrap();
        keep(&dir, 1, &names("c d"), b"cd").unwrap();
        keep(&dir, 2, &names("e"), b"e").unwrap();
        let abc = b"abc\n\xff".to_vec();
        assert_eq!(found(&dir, 1, "a c"), (vec![abc.clone()], "".into()));
        assert_eq!(
            found(&dir, 1, "d e a b"),
            (vec![abc, b"cd".to_vec()], "e".into())
        );
        assert_eq!(found(&dir, 3, "a"), (vec![], "a".into()));
        assert_eq!(found(&dir.join("none"), 1, "a"), (vec![], "a".into()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Kernels include both headers of frugl, so a new version of one of them
    /// compiles every kernel again. The header of the step is for its host.
    #[test]
    fn a_new_header_compiles_every_kernel() {
        let cache = new_temp_dir("test").unwrap();
        let new = |changed: &str| {
            let files = ["frugl_rt.h", "step.h", "frugl_cuda.h", "step.cu"].map(|name| {
                let text = if name == changed { "new" } else { "" };
                (name.to_string(), text.to_string())
            });
            let dir = new_temp_dir("test").unwrap();
            let pieces = Pieces::write(&dir, Some(&cache), &files, b"1").unwrap();
            for name in pieces.new_names() {
                std::fs::write(dir.join(format!("{name}.fatbin")), "code").unwrap();
            }
            pieces.keep(&dir, &cache);
            std::fs::remove_dir_all(&dir).unwrap();
            pieces.new_names().count()
        };
        assert_eq!(["", "", "step.h"].map(new), [1, 0, 0]);
        assert_eq!(["frugl_rt.h", "frugl_cuda.h"].map(new), [1, 1]);
        std::fs::remove_dir_all(&cache).unwrap();
    }

    /// A piece cut at any length, with any byte changed or not renamed yet
    /// is not used, and compiling it again replaces it.
    #[test]
    fn a_damaged_piece_is_never_used() {
        let dir = new_temp_dir("test").unwrap();
        let keep = || keep(&dir, 1, &names("a b"), b"code").unwrap();
        keep();
        let path = std::fs::read_dir(&dir).unwrap().next().unwrap();
        let path = path.unwrap().path();
        let good = std::fs::read(&path).unwrap();
        for i in 0..good.len() {
            let mut flipped = good.clone();
            flipped[i] ^= 1;
            for bad in [&good[..i], &flipped] {
                std::fs::write(&path, bad).unwrap();
                assert_eq!(found(&dir, 1, "a b"), (vec![], "a b".into()), "{i}");
            }
        }
        let _ = std::fs::remove_file(&path);
        std::fs::write(path.with_extension("part1"), &good).unwrap();
        assert_eq!(found(&dir, 1, "a b"), (vec![], "a b".into()));
        keep();
        assert_eq!(found(&dir, 1, "a b"), (vec![b"code".to_vec()], "".into()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Pieces of programs that nobody trains any more do not pile up, and
    /// neither do files that a stopped frugl left behind.
    #[test]
    fn the_cache_keeps_a_limited_number_of_pieces() {
        let dir = new_temp_dir("test").unwrap();
        std::fs::write(dir.join("new0.fatbin"), "code").unwrap();
        std::fs::write(dir.join("kernels-old.part1"), "half").unwrap();
        for i in 0..KEEP + 3 {
            let new = vec![("new0".into(), vec![format!("k{i}")])];
            Pieces { toolkit: 1, new }.keep(&dir, &dir);
        }
        let files = std::fs::read_dir(&dir).unwrap();
        let names = files.map(|f| f.unwrap().file_name().into_string().unwrap());
        let mut kept: Vec<_> = names.filter(|n| n.starts_with("kernels-")).collect();
        assert_eq!(kept.len(), KEEP);
        kept.retain(|n| n.contains(".part"));
        assert!(kept.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn batches_hold_every_kernel_once_in_equal_parts() {
        assert!(batches(&[], 4).is_empty());
        assert_eq!(batches(&[(HEADER, "")], 4), [[(HEADER, "")]]);
        let text = "x".repeat(BATCH_BYTES / 4 + 1);
        let kernels = ["a", "b", "c", "d", "e", "f", "g", "h"].map(|n| (n, text.as_str()));
        let split = batches(&kernels, 1);
        assert_eq!(split.concat(), kernels);
        assert_eq!(split.iter().map(Vec::len).collect::<Vec<_>>(), [3, 3, 2]);
        // Every core has work if the batches are not too small for that.
        assert_eq!(batches(&kernels, 4).len(), 4);
        assert_eq!(batches(&kernels[..2], 4).len(), 2);
        let small = kernels.map(|k| (k.0, &k.1[..SMALL_BATCH_BYTES / 2]));
        assert_eq!(batches(&small[..2], 4).len(), 1);
        // The kernels of the header count too.
        let with = [&[(HEADER, "")][..], &small[..2]].concat();
        assert_eq!(batches(&with, 4), [&with[..2], &with[2..]]);
    }
}
