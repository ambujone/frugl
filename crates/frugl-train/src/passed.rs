//! A record that the check of a small copy passed (see
//! [`crate::selfcheck`]), for the next start of the same job: a file
//! `checked-<key>` beside the compiled steps. The key is a hash of all that the
//! check depends on, so after a change of any of it the check runs again.

use crate::kernels::{checksum, put};
use crate::native::{Fnv, cuda_gpus, prune};
use crate::{COptions, Checked, Weights};
use frugl_codegen_c::CC;
use frugl_plan::Fit;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The most records a cache directory keeps.
const KEEP: usize = 256;

/// How the names of the variables start that change what a compiler, the loader
/// of libraries, the C library, CUDA or frugl does, and of the one that names
/// the processor on Windows.
const VARS: &str = "PATH CC CPATH C_ CPLUS COMPILER_ GCC_ LIBRARY_ LD_ DYLD_ GLIBC_ NIX_ SDKROOT \
                    DEVELOPER_ MACOSX_ CUDA_ NVCC_ FRUGL_ PROCESSOR_";

/// What the C compiler is asked for: its version, the programs that it runs
/// and all that the headers of a step say.
const ASKED: &str = "--version|-print-prog-name=cc1|-print-prog-name=as|-print-prog-name=ld|\
                     -E -dD -include math.h -include stdint.h -include stdio.h -include stdlib.h \
                     -include string.h -include pthread.h -include unistd.h -xc /dev/null";

/// What the check of `src`, planned as `like`, depends on, but for what
/// [`record`] adds. `None` if frugl cannot read its own program.
pub(crate) fn inputs(
    src: &str,
    weights: Weights,
    like: &Fit,
    native: Option<&COptions>,
) -> Option<Fnv> {
    let mut key = Fnv::default();
    // All of frugl, since another build of the same version may differ. A test
    // build has hundreds of megabytes and this loop is not optimized there.
    let frugl = std::fs::read(std::env::current_exe().ok()?).ok()?;
    let (words, rest) = frugl.as_chunks();
    for word in words {
        key.0 = (key.0 ^ u64::from_le_bytes(*word)).wrapping_mul(0x0100_0000_01b3);
        key.0 = key.0.rotate_left(23);
    }
    key.write(rest);
    key.write(src.as_bytes());
    key.write(format!("{weights:?} {native:?} {like:?}").as_bytes());
    let path = std::env::var_os("PATH").unwrap_or_default();
    // The file that runs as `program`, which may be a whole path.
    let found = |program: &str| {
        let mut files = std::env::split_paths(&path).map(|dir| dir.join(program));
        file(&files.find(|p| runs(p)).unwrap_or_default())
    };
    let says = |program: &str, args: &str| {
        let out = Command::new(program).args(args.split_whitespace()).output();
        String::from_utf8_lossy(&out.map(|o| o.stdout).unwrap_or_default()).into_owned()
    };
    for args in ASKED.split('|') {
        let said = says(CC, args);
        key.write(said.as_bytes());
        if args.starts_with("-print") {
            key.write(found(said.trim()).as_bytes());
        }
    }
    if cfg!(target_os = "macos") {
        key.write(says("sysctl", "-n machdep.cpu.brand_string").as_bytes());
    }
    // The check runs no CUDA kernel, so a slow `nvcc` is not asked for its version.
    for program in [CC, "nvcc"] {
        key.write(found(program).as_bytes());
    }
    let mut vars: Vec<_> = std::env::vars_os().collect();
    vars.sort();
    for (name, value) in vars {
        let name = name.as_encoded_bytes();
        if VARS.split(' ').any(|v| name.starts_with(v.as_bytes())) {
            key.write(name);
            key.write(value.as_encoded_bytes());
        }
    }
    // The system, the NVIDIA driver, the GPUs and the processor.
    let mut about = vec![
        PathBuf::from("/System/Library/CoreServices/SystemVersion.plist"),
        "/proc/driver/nvidia/version".into(),
    ];
    let gpus = std::fs::read_dir("/proc/driver/nvidia/gpus").into_iter();
    about.extend(
        gpus.flatten()
            .flatten()
            .map(|g| g.path().join("information")),
    );
    about.sort();
    for path in about {
        key.write(&std::fs::read(path).unwrap_or_default());
    }
    if like.target.cuda() {
        key.write(format!("{:?}", cuda_gpus()).as_bytes());
    }
    // The check splits its kernels among as many threads as the step.
    key.write(format!("{:?}", std::thread::available_parallelism().ok()).as_bytes());
    key.write(processor().as_bytes());
    Some(key)
}

/// The processor and what it can do, as far as the system says it in a file or
/// a variable.
pub(crate) fn processor() -> String {
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let names = ["model name", "flags", "cpu cores", "CPU part", "Features"];
    let lines = names.map(|of| cpu.lines().find(|l| l.starts_with(of)));
    format!("{lines:?} {:?}", std::env::var_os("PROCESSOR_IDENTIFIER"))
}

/// Whether a shell runs the file at `path` as a program.
fn runs(path: &Path) -> bool {
    #[cfg(unix)]
    let may = |m: &std::fs::Metadata| std::os::unix::fs::PermissionsExt::mode(&m.permissions());
    #[cfg(not(unix))]
    let may = |_: &std::fs::Metadata| 0o111;
    let about = path.metadata();
    about.is_ok_and(|m| m.is_file() && may(&m) & 0o111 != 0)
}

/// The file at `path`, its size and when it changed. A copy can keep the time
/// of what it holds but on Unix not the time of the file itself.
fn file(path: &Path) -> String {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    let path = path.canonicalize().unwrap_or_default();
    let about = path.metadata();
    #[cfg(unix)]
    let itself = about.as_ref().map(|m| (m.ctime(), m.ctime_nsec())).ok();
    #[cfg(not(unix))]
    let itself = ();
    let about = about.map(|m| (m.len(), m.modified().ok()));
    format!("{path:?} {:?} {itself:?}", about.ok())
}

/// The record in `cache` of a check with the [`inputs`] `key`, once the run has
/// loaded its step: `code` names that by its code, compiler and flags. The C
/// library and the NVIDIA driver, which are loaded by then, count too.
pub(crate) fn record(cache: &Path, mut key: Fnv, code: u64) -> PathBuf {
    key.write(&code.to_le_bytes());
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut libs: Vec<&str> = (maps.lines().filter_map(|l| l.find('/').map(|at| &l[at..])))
        .filter(|path| {
            let name = path.rsplit('/').next().unwrap_or_default();
            let starts = ["libc.", "libc-", "libm.", "libm-", "ld-musl", "libcuda."];
            starts.iter().any(|s| name.starts_with(s))
        })
        .collect();
    libs.sort_unstable();
    libs.dedup();
    for lib in libs {
        key.write(file(Path::new(lib)).as_bytes());
    }
    cache.join(format!("checked-{:016x}", key.0))
}

/// What the record at `path` says: its own name, what the check covered and a
/// checksum.
fn text(path: &Path, c: &Checked) -> String {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let line = format!("{name} {} {} {}", c.gradients, c.trained, c.compiled);
    let sum = u64::from_le_bytes(checksum(line.as_bytes()));
    format!("{line} {sum:016x}\n")
}

/// What the check covered, if there is a whole record at `path`.
pub(crate) fn find(path: &Path) -> Option<Checked> {
    let found = std::fs::read_to_string(path).ok()?;
    let mut words = found.split(' ').skip(1);
    let checked = Checked {
        gradients: words.next()?.parse().ok()?,
        trained: words.next()?.parse().ok()?,
        compiled: words.next()?.parse().ok()?,
        before: true,
    };
    let whole = found == text(path, &checked);
    whole.then(|| crate::sys::touch(path)).map(|()| checked)
}

/// Records at `path` that the check passed. Without a record the next run
/// checks again.
pub(crate) fn keep(path: &Path, checked: &Checked) {
    let _ = put(path, text(path, checked).as_bytes());
    if let Some(cache) = path.parent() {
        prune(cache, "checked-", "", KEEP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_plan::{Allow, fit_for};
    use frugl_sched::Target;

    fn checked() -> Checked {
        Checked {
            gradients: 11,
            trained: 18,
            compiled: true,
            before: false,
        }
    }

    #[test]
    fn a_damaged_or_renamed_record_is_never_used() {
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        let path = dir.join("checked-0");
        keep(&path, &checked());
        let c = find(&path).unwrap();
        assert_eq!((c.gradients, c.trained, c.compiled), (11, 18, true));
        assert!(c.before);
        let good = std::fs::read(&path).unwrap();
        for i in 0..good.len() {
            let mut flipped = good.clone();
            flipped[i] ^= 1;
            for bad in [&good[..i], &flipped] {
                std::fs::write(&path, bad).unwrap();
                assert!(find(&path).is_none(), "{i}");
            }
        }
        std::fs::write(dir.join("checked-1"), &good).unwrap();
        assert!(find(&dir.join("checked-1")).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A compiler that was replaced by one of the same size and time has
    /// another key, and a file that does not run is no compiler.
    #[cfg(unix)]
    #[test]
    fn a_replaced_program_is_another_one() {
        use std::os::unix::fs::PermissionsExt;
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        let (path, new) = (dir.join("cc"), dir.join("new"));
        std::fs::write(&path, "one").unwrap();
        assert!(!runs(&path) && !runs(&dir));
        std::fs::set_permissions(&path, PermissionsExt::from_mode(0o755)).unwrap();
        assert!(runs(&path));
        let (before, time) = (file(&path), path.metadata().unwrap().modified().unwrap());
        assert_eq!(before, file(&path));
        // The clock of a file system moves every few milliseconds.
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::fs::write(&new, "two").unwrap();
        let opened = std::fs::File::options().write(true).open(&new).unwrap();
        opened.set_modified(time).unwrap();
        std::fs::rename(&new, &path).unwrap();
        assert_eq!(path.metadata().unwrap().modified().unwrap(), time);
        assert_ne!(before, file(&path));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Each input alone gives another key.
    #[test]
    fn the_key_holds_the_program_the_plan_the_flags_and_the_code() {
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let g = frugl_front::compile(src).unwrap().graph;
        let plan = |target| fit_for(&g, None, Allow::default(), target).unwrap();
        let (c, cuda) = (plan(Target::Cpu), plan(Target::Cuda));
        let opts = COptions::default();
        let flags = COptions {
            portable_gemm: !opts.portable_gemm,
            ..opts.clone()
        };
        let key = |src: &str, weights, like: &Fit, native: Option<&COptions>, code| {
            let key = inputs(src, weights, like, native).unwrap();
            record(Path::new("cache"), key, code)
        };
        let mut keys = vec![
            key(src, Weights::F32, &c, Some(&opts), 1),
            key(&format!("{src} "), Weights::F32, &c, Some(&opts), 1),
            key(src, Weights::Bf16, &c, Some(&opts), 1),
            key(src, Weights::F32, &cuda, Some(&opts), 1),
            key(src, Weights::F32, &c, Some(&flags), 1),
            key(src, Weights::F32, &c, None, 1),
            key(src, Weights::F32, &c, Some(&opts), 2),
        ];
        assert_eq!(keys[0], key(src, Weights::F32, &c, Some(&opts), 1));
        let all = keys.len();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), all);
    }
}
