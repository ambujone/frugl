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

/// The variables that change what a compiler, the loader of libraries or the C
/// library does, the processor on Windows and the threads of a step.
const VARS: &str = "PATH CPATH C_INCLUDE_PATH COMPILER_PATH GCC_EXEC_PREFIX LIBRARY_PATH \
                    LD_LIBRARY_PATH LD_PRELOAD DYLD_LIBRARY_PATH GLIBC_TUNABLES SDKROOT \
                    DEVELOPER_DIR PROCESSOR_IDENTIFIER FRUGL_THREADS";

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
    // All of frugl, since another build of the same version may differ.
    for word in std::fs::read(std::env::current_exe().ok()?).ok()?.chunks(8) {
        let mut bytes = [0; 8];
        bytes[..word.len()].copy_from_slice(word);
        key.0 = (key.0 ^ u64::from_le_bytes(bytes)).wrapping_mul(0x0100_0000_01b3);
        key.0 = key.0.rotate_left(23);
    }
    key.write(src.as_bytes());
    key.write(format!("{weights:?} {native:?} {like:?}").as_bytes());
    let path = std::env::var_os("PATH").unwrap_or_default();
    // The file that runs as `program`, which may be a whole path.
    let found = |program: &str| {
        let mut files = std::env::split_paths(&path).map(|dir| dir.join(program));
        file(&files.find(|p| p.is_file()).unwrap_or_default())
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
    key.write(says("nvcc", "--version").as_bytes());
    if cfg!(target_os = "macos") {
        key.write(says("sysctl", "-n machdep.cpu.brand_string").as_bytes());
    }
    for program in [CC, "nvcc"] {
        key.write(found(program).as_bytes());
    }
    for var in VARS.split(' ') {
        key.write(std::env::var_os(var).unwrap_or_default().as_encoded_bytes());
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
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    // The check splits its kernels among as many threads as the step.
    key.write(format!("{:?}", std::thread::available_parallelism().ok()).as_bytes());
    for of in ["model name", "flags", "cpu cores", "CPU part", "Features"] {
        let line = cpu.lines().find(|l| l.starts_with(of));
        key.write(line.unwrap_or_default().as_bytes());
    }
    Some(key)
}

/// The file at `path`, its size and when it changed.
fn file(path: &Path) -> String {
    let path = path.canonicalize().unwrap_or_default();
    let about = path.metadata().map(|m| (m.len(), m.modified().ok()));
    format!("{path:?} {:?}", about.ok())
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
