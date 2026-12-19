//! Folders that only the user who runs frugl can open. frugl compiles code
//! in them and then loads or runs it, so nobody else may change their files.

use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Creates a new folder for `what` in the system's folder for temporary
/// files. On Unix only this user can open it. A name that is taken is left
/// alone and the next one is tried. The caller removes the folder.
pub fn new_temp_dir(what: &str) -> Result<PathBuf, (PathBuf, Error)> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    new_dir(&std::env::temp_dir(), what, &NEXT)
}

/// Creates the first folder `frugl-<what>-<process>-<next>` in `base` that
/// is not there yet. The error has the name that failed.
fn new_dir(base: &Path, what: &str, next: &AtomicUsize) -> Result<PathBuf, (PathBuf, Error)> {
    let process = std::process::id();
    loop {
        let n = next.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("frugl-{what}-{process}-{n}"));
        // This fails if the name is taken, also by a file or a link.
        match builder().create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err((dir, e)),
        }
    }
}

/// Creates the folder `dir` and the missing ones above it. On Unix only
/// this user can open those it creates. A folder that is there already
/// keeps its permissions.
pub fn create_private_dir_all(dir: &Path) -> Result<(), Error> {
    builder().recursive(true).create(dir)
}

fn builder() -> std::fs::DirBuilder {
    #[allow(unused_mut)]
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder, a file and a broken link that have the names that come
    /// first stay as they are.
    #[test]
    fn a_taken_name_is_skipped() {
        let base = new_temp_dir("test").unwrap();
        let name = |n: usize| base.join(format!("frugl-x-{}-{n}", std::process::id()));
        std::fs::create_dir(name(0)).unwrap();
        std::fs::write(name(0).join("mine"), "").unwrap();
        std::fs::write(name(1), "").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(base.join("nowhere"), name(2)).unwrap();
        let first = if cfg!(unix) { 3 } else { 2 };
        let next = AtomicUsize::new(0);
        assert_eq!(new_dir(&base, "x", &next).unwrap(), name(first));
        assert_eq!(new_dir(&base, "x", &next).unwrap(), name(first + 1));
        assert_eq!(std::fs::read_dir(name(0)).unwrap().count(), 1);
        assert_eq!(std::fs::read_dir(name(first)).unwrap().count(), 0);
        assert!(!base.join("nowhere").exists());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn a_folder_that_cannot_be_created_is_an_error() {
        let base = new_temp_dir("test").unwrap();
        let next = AtomicUsize::new(0);
        let (dir, e) = new_dir(&base.join("missing"), "x", &next).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::NotFound);
        assert!(dir.starts_with(base.join("missing")));
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn only_the_user_can_open_new_folders() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let base = new_temp_dir("test").unwrap();
        assert_eq!(mode(&base), 0o700);
        let dir = base.join("a/b");
        create_private_dir_all(&dir).unwrap();
        assert_eq!((mode(&base.join("a")), mode(&dir)), (0o700, 0o700));
        // One that is there already is fine.
        create_private_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&base).unwrap();
    }
}
