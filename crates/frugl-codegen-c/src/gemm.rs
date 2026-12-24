//! Which GEMM a generated model is built with and the `cc` flags for it.
//!
//! `frugl_sgemm` in `frugl_rt.h` calls Accelerate on macOS, the
//! `cblas_sgemm` of a CBLAS library such as OpenBLAS, or the portable GEMM.
//! [`GemmLib::from_env`] picks one for this machine: Accelerate on macOS,
//! elsewhere the first CBLAS library that a probe program links and runs
//! with, and the portable GEMM if there is none. The environment variable
//! `FRUGL_BLAS` overrides the choice.
//!
//! The generated C runs GEMMs on its own thread pool, so a CBLAS library
//! must not start threads under it. The probe also finds the function
//! that sets the library to one thread, which the pool then calls.

use crate::{CC, create_private_dir_all, new_temp_dir};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The environment variable that picks the GEMM: `auto` (the default),
/// `portable`, `accelerate`, or the name of a CBLAS library to link, such
/// as `openblas` for `-lopenblas`.
pub const BLAS_VAR: &str = "FRUGL_BLAS";

/// The libraries `auto` tries, in order. `openblasp` is the threaded
/// OpenBLAS on systems where `openblas` is the serial one. Reference BLAS
/// is left out: it is slower than the portable GEMM.
const CANDIDATES: [&str; 3] = ["openblasp", "openblas", "blis"];

/// Calls `cblas_sgemm` as `frugl_sgemm` does, with both transpose flags
/// and a nonzero beta, and fails unless the product is right. With the
/// macro of a [`LibThreads`] it first sets the library to one thread, as
/// `frugl_rt.h` does. With [`PROBE_ANY`] it does so with the function that
/// the library has and prints the name of its [`LibThreads`].
const PROBE: &str = "\
#include <stddef.h>
#include <stdio.h>
void cblas_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a,
                 int lda, const float *b, int ldb, float beta, float *c, int ldc);
#if defined(FRUGL_PROBE_ANY)
/* A function that a shared library lacks links as a null pointer. */
void openblas_set_num_threads(int n) __attribute__((weak));
void bli_thread_set_num_threads(ptrdiff_t n) __attribute__((weak));
#else
void openblas_set_num_threads(int n);
void bli_thread_set_num_threads(ptrdiff_t n);
#endif
int main(void)
{
    float a[6] = {1, 2, 3, 4, 5, 6}, b[6] = {1, 0, 2, 1, 0, 3}, c[4] = {1, 1, 1, 1};
    float d[4] = {0, 0, 0, 0};
    const char *threads = \"\";
#if defined(FRUGL_PROBE_ANY)
    if (openblas_set_num_threads) {
        openblas_set_num_threads(1);
        threads = \"openblas\";
    } else if (bli_thread_set_num_threads) {
        bli_thread_set_num_threads(1);
        threads = \"blis\";
    }
#elif defined(FRUGL_CBLAS_OPENBLAS)
    openblas_set_num_threads(1);
#elif defined(FRUGL_CBLAS_BLIS)
    bli_thread_set_num_threads(1);
#endif
    cblas_sgemm(101, 111, 112, 2, 2, 3, 2.0f, a, 3, b, 3, 1.0f, c, 2);
    cblas_sgemm(101, 112, 111, 2, 2, 2, 1.0f, a, 3, b, 3, 0.0f, d, 2);
    if (!(c[0] == 15 && c[1] == 21 && c[2] == 33 && c[3] == 45 && d[0] == 5 && d[1] == 0 &&
          d[2] == 7 && d[3] == 0))
        return 1;
    puts(threads);
    return 0;
}
";

/// The `cc` flag that makes one run of [`PROBE`] find the function that
/// sets the library to one thread. It needs a linker that takes a weak
/// function for a null pointer, as the ones for ELF do.
const PROBE_ANY: &str = "-DFRUGL_PROBE_ANY";

/// How to set a CBLAS library to one thread.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LibThreads {
    /// With OpenBLAS's `openblas_set_num_threads`.
    OpenBlas,
    /// With BLIS's `bli_thread_set_num_threads`.
    Blis,
}

impl LibThreads {
    fn flag(self) -> &'static str {
        match self {
            LibThreads::OpenBlas => "-DFRUGL_CBLAS_OPENBLAS",
            LibThreads::Blis => "-DFRUGL_CBLAS_BLIS",
        }
    }

    /// The name in the file of [`GemmLib::remember`].
    fn name(self) -> &'static str {
        match self {
            LibThreads::OpenBlas => "openblas",
            LibThreads::Blis => "blis",
        }
    }
}

/// Whether `name` can follow `-l`: no spaces and nothing a shell or `cc`
/// reads as more than a name.
fn is_name(name: &str) -> bool {
    !name.is_empty() && (name.chars()).all(|c| c.is_ascii_alphanumeric() || "_-.+".contains(c))
}

/// The answer of this process, which [`GemmLib::from_env`] finds once.
static FOUND: OnceLock<Result<GemmLib, String>> = OnceLock::new();

/// The value of `FRUGL_BLAS`.
fn request() -> String {
    std::env::var(BLAS_VAR).unwrap_or_default()
}

/// A CBLAS library that the probe linked and ran with.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Cblas {
    /// The library's name, as in `-l<name>`.
    pub name: String,
    /// The directory it was found in, if `cc` does not search it itself.
    pub dir: Option<String>,
    /// How the thread pool sets it to one thread. `None` if it has neither
    /// function: it then must not run threads of its own.
    pub threads: Option<LibThreads>,
}

/// The GEMM of a generated model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GemmLib {
    /// The GEMM of `frugl_rt.h`, which sums in the interpreter's order.
    Portable,
    /// Accelerate's `cblas_sgemm`, on macOS.
    Accelerate,
    Cblas(Cblas),
}

impl GemmLib {
    /// The GEMM for this machine, or the one `FRUGL_BLAS` names. Fails if
    /// that one cannot be used. The answer is found once per process.
    pub fn from_env() -> Result<GemmLib, String> {
        FOUND
            .get_or_init(|| {
                let request = request();
                GemmLib::find(&request).map_err(|e| format!("{BLAS_VAR}={request}: {e}"))
            })
            .clone()
    }

    /// The CBLAS library that [`GemmLib::from_env`] most likely finds, from
    /// the names of the files that `cc` links on Linux. It takes a few
    /// milliseconds, so a model can compile with it while the probe runs.
    /// Load that model only once [`GemmLib::from_env`] gives the same.
    /// `None` if an earlier run kept another answer in `dir`: a library can
    /// have a file and not work.
    pub fn likely(dir: Option<&Path>) -> Option<GemmLib> {
        if let Some(found) = FOUND.get() {
            return found.clone().ok();
        }
        if !cfg!(target_os = "linux") {
            return None;
        }
        let request = request();
        let names = match request.as_str() {
            "" | "auto" => CANDIDATES.to_vec(),
            name if is_name(name) => vec![name],
            _ => return None,
        };
        let name = names.into_iter().find(|name| {
            let file = format!("lib{name}.so");
            let out = Command::new(CC)
                .arg(format!("-print-file-name={file}"))
                .output();
            // `cc` gives back the bare name of a file that it does not find.
            out.is_ok_and(|o| {
                let path = String::from_utf8_lossy(&o.stdout);
                o.status.success() && path.trim() != file
            })
        })?;
        let threads = match name {
            "openblasp" | "openblas" => LibThreads::OpenBlas,
            "blis" => LibThreads::Blis,
            _ => return None,
        };
        let likely = GemmLib::Cblas(Cblas {
            name: name.to_string(),
            dir: None,
            threads: Some(threads),
        });
        let noted = |dir| GemmLib::note(dir, &request).is_some_and(|note| note.exists());
        match dir.filter(|dir| noted(dir)) {
            Some(dir) => GemmLib::recall(dir, &request).filter(|kept| *kept == likely),
            None => Some(likely),
        }
    }

    /// The CBLAS library that [`GemmLib::from_env`] found in an earlier
    /// run that called [`GemmLib::remember`] with `dir`, without the
    /// probe, which runs `cc` several times. The library may be gone since
    /// then or another may come first now, so this is only good to find a
    /// model that was compiled with it and still loads. Compile with the
    /// answer of [`GemmLib::from_env`].
    pub fn remembered(dir: &Path) -> Option<GemmLib> {
        match FOUND.get() {
            Some(found) => found
                .clone()
                .ok()
                .filter(|f| matches!(f, GemmLib::Cblas(_))),
            None => GemmLib::recall(dir, &request()),
        }
    }

    /// Keeps this answer of [`GemmLib::from_env`] in `dir` for
    /// [`GemmLib::remembered`] and [`GemmLib::likely`]. A run that found no
    /// library keeps only that: the next one probes again, so it finds one
    /// that is installed later.
    pub fn remember(&self, dir: &Path) {
        self.keep(dir, &request());
    }

    /// The file in `dir` with the answer to `request`.
    fn note(dir: &Path, request: &str) -> Option<PathBuf> {
        match request {
            "" | "auto" => Some(dir.join("blas-auto")),
            name if is_name(name) => Some(dir.join(format!("blas-{name}"))),
            _ => None,
        }
    }

    fn recall(dir: &Path, request: &str) -> Option<GemmLib> {
        let text = std::fs::read_to_string(GemmLib::note(dir, request)?).ok()?;
        let mut lines = text.lines();
        let (name, lib_dir, threads) = (lines.next()?, lines.next()?, lines.next()?);
        let threads = match threads {
            "" => None,
            t => Some(
                [LibThreads::OpenBlas, LibThreads::Blis]
                    .into_iter()
                    .find(|l| l.name() == t)?,
            ),
        };
        (is_name(name) && lines.next().is_none()).then(|| {
            GemmLib::Cblas(Cblas {
                name: name.to_string(),
                dir: Some(lib_dir.to_string()).filter(|d| !d.is_empty()),
                threads,
            })
        })
    }

    fn keep(&self, dir: &Path, request: &str) {
        let Some(note) = GemmLib::note(dir, request) else {
            return;
        };
        let text = match self {
            GemmLib::Cblas(lib) => format!(
                "{}\n{}\n{}\n",
                lib.name,
                lib.dir.as_deref().unwrap_or(""),
                lib.threads.map_or("", LibThreads::name)
            ),
            // [`GemmLib::recall`] reads no library from this.
            _ => "none\n".into(),
        };
        if std::fs::read_to_string(&note).is_ok_and(|kept| kept == text) {
            return;
        }
        // Write, then rename, so that no run reads half an answer. The
        // answer only saves time, so a failure to keep it is not an error.
        let part = note.with_extension(format!("part{}", std::process::id()));
        let kept = create_private_dir_all(dir).is_ok()
            && std::fs::write(&part, text).is_ok()
            && std::fs::rename(&part, &note).is_ok();
        // A full disk can leave part of it.
        if !kept {
            let _ = std::fs::remove_file(&part);
        }
    }

    /// The GEMM that `request`, a value of `FRUGL_BLAS`, asks for.
    pub fn find(request: &str) -> Result<GemmLib, String> {
        match request {
            "" | "auto" if cfg!(target_os = "macos") => Ok(GemmLib::Accelerate),
            "" | "auto" => {
                // The first candidate in order that works is taken, as when
                // they were probed one after another.
                for probe in at_once(&CANDIDATES, |name| probe(name))? {
                    if let Ok(lib) = probe? {
                        return Ok(GemmLib::Cblas(lib));
                    }
                }
                Ok(GemmLib::Portable)
            }
            "portable" => Ok(GemmLib::Portable),
            "accelerate" if cfg!(target_os = "macos") => Ok(GemmLib::Accelerate),
            "accelerate" => Err("Accelerate needs macOS".into()),
            name => {
                if !is_name(name) {
                    return Err(
                        "expected auto, portable, accelerate or a library name such as openblas"
                            .into(),
                    );
                }
                probe(name)?.map(GemmLib::Cblas)
            }
        }
    }

    /// The `cc` flags that build a generated model with this GEMM: those
    /// that compile it, then those that link it. They go after the source
    /// files.
    pub fn flags(&self) -> Vec<String> {
        [self.compile_flags(), self.link_flags()].concat()
    }

    /// The `cc` flags that compile a generated model with this GEMM.
    pub fn compile_flags(&self) -> Vec<String> {
        match self {
            GemmLib::Portable => vec!["-DFRUGL_GEMM_PORTABLE".into()],
            GemmLib::Accelerate => Vec::new(),
            GemmLib::Cblas(lib) => {
                let mut flags = vec!["-DFRUGL_GEMM_CBLAS".to_string()];
                flags.extend(lib.threads.map(|t| t.flag().to_string()));
                flags
            }
        }
    }

    /// The `cc` flags that link a generated model with this GEMM.
    pub fn link_flags(&self) -> Vec<String> {
        match self {
            GemmLib::Portable => Vec::new(),
            GemmLib::Accelerate => vec!["-framework".into(), "Accelerate".into()],
            GemmLib::Cblas(lib) => {
                let mut flags: Vec<String> = lib.dir.iter().map(|d| format!("-L{d}")).collect();
                flags.push(format!("-l{}", lib.name));
                flags
            }
        }
    }

    /// A name for messages.
    pub fn describe(&self) -> String {
        match self {
            GemmLib::Portable => "portable".into(),
            GemmLib::Accelerate => "Accelerate".into(),
            GemmLib::Cblas(lib) if lib.threads == Some(LibThreads::OpenBlas) => "OpenBLAS".into(),
            GemmLib::Cblas(lib) => format!("lib{}", lib.name),
        }
    }
}

/// Links and runs the probe with `-l<name>`: first as `cc` finds the
/// library, then, on macOS, in the directories Homebrew keeps it in
/// without linking it into its prefix. The inner error says why the
/// library cannot be used. The outer one says that a thread of the probe
/// did not start or panicked.
fn probe(name: &str) -> Result<Result<Cblas, String>, String> {
    let dir = match new_temp_dir("blas") {
        Ok(dir) => dir,
        Err((dir, e)) => return Ok(Err(format!("{}: {e}", dir.display()))),
    };
    let found = probe_from(&dir, name);
    let _ = std::fs::remove_dir_all(&dir);
    found
}

/// As [`probe`], with the files of the programs in `dir`.
fn probe_from(dir: &Path, name: &str) -> Result<Result<Cblas, String>, String> {
    let mut dirs = vec![None];
    if cfg!(target_os = "macos") {
        dirs.push(Some(format!("/opt/homebrew/opt/{name}/lib")));
        dirs.push(Some(format!("/usr/local/opt/{name}/lib")));
    }
    let mut first = None;
    for lib_dir in dirs {
        if lib_dir.as_ref().is_some_and(|d| !Path::new(d).is_dir()) {
            continue;
        }
        let lib = Cblas {
            name: name.to_string(),
            dir: lib_dir,
            threads: None,
        };
        let with = |threads| Cblas {
            threads,
            ..lib.clone()
        };
        let kinds = [LibThreads::OpenBlas, LibThreads::Blis];
        let threads = if cfg!(target_os = "linux") {
            // One program finds the function that sets the library to one
            // thread. A static library gives a weak function only if
            // something else needs it, so a library that seems to have
            // none is probed again with each.
            match probe_in(dir, &lib, true) {
                Ok(None) => {
                    let probes = at_once(&kinds, |&t| probe_in(dir, &with(Some(t)), false))?;
                    Ok(probes.into_iter().find_map(Result::ok).flatten())
                }
                found => found,
            }
        } else {
            // The probes with each function run next to the plain one. They
            // count only if that one works.
            let all = [None, Some(kinds[0]), Some(kinds[1])];
            let mut probes = at_once(&all, |&t| probe_in(dir, &with(t), false))?.into_iter();
            let plain = probes.next().unwrap_or(Ok(None));
            // Only the library's own function links and runs.
            plain.map(|_| probes.find_map(Result::ok).flatten())
        };
        match threads {
            Ok(threads) => return Ok(Ok(with(threads))),
            Err(e) => first = first.or(Some(e)),
        }
    }
    Ok(Err(first.unwrap()))
}

/// Runs `f` on every item at the same time, each on its own thread, and
/// gives the answers in the order of the items. Fails if a thread does not
/// start or panics, after the other threads end.
fn at_once<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Result<Vec<R>, String> {
    let f = &f;
    std::thread::scope(|s| {
        let threads: Vec<_> = (items.iter())
            .map(|item| std::thread::Builder::new().spawn_scoped(s, move || f(item)))
            .collect();
        let mut answers = Vec::new();
        let mut error = None;
        for thread in threads {
            match thread.map(|t| t.join()) {
                Ok(Ok(answer)) => answers.push(answer),
                Ok(Err(_)) => error = error.or(Some("a thread panicked".to_string())),
                Err(e) => error = error.or(Some(format!("cannot start a thread: {e}"))),
            }
        }
        error.map_or(Ok(answers), Err)
    })
}

/// Links and runs [`PROBE`] with `lib` in `dir`, with [`PROBE_ANY`] if
/// `any`. Gives the function that the program set the library to one
/// thread with.
fn probe_in(dir: &Path, lib: &Cblas, any: bool) -> Result<Option<LibThreads>, String> {
    let io = |e: std::io::Error| format!("{}: {e}", dir.display());
    // Probes of one library run at the same time, so each has its files.
    let name = format!("probe{}", lib.threads.map_or("", LibThreads::name));
    let source = format!("{name}.c");
    std::fs::write(dir.join(&source), PROBE).map_err(io)?;
    let exe = dir.join(&name);
    let out = Command::new(CC)
        .current_dir(dir)
        .args(["-std=c99", &source, "-o"])
        .arg(&exe)
        .args(any.then_some(PROBE_ANY))
        .args(&GemmLib::Cblas(lib.clone()).flags()[1..])
        .output()
        .map_err(|e| format!("cannot run `{CC}`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let why = stderr.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        return Err(format!("cannot link with -l{}: {}", lib.name, why.trim()));
    }
    match Command::new(&exe).output() {
        Ok(o) if o.status.success() => {
            let printed = String::from_utf8_lossy(&o.stdout);
            let printed = [LibThreads::OpenBlas, LibThreads::Blis]
                .into_iter()
                .find(|t| printed.trim() == t.name());
            Ok(lib.threads.or(printed))
        }
        _ => Err(format!(
            "a program linked with -l{} does not run or gives a wrong `cblas_sgemm` product",
            lib.name
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_name_a_gemm_or_fail() {
        assert_eq!(GemmLib::find("portable"), Ok(GemmLib::Portable));
        assert_eq!(GemmLib::Portable.flags(), ["-DFRUGL_GEMM_PORTABLE"]);
        if cfg!(target_os = "macos") {
            assert_eq!(GemmLib::find("auto"), Ok(GemmLib::Accelerate));
            assert_eq!(GemmLib::find("accelerate"), Ok(GemmLib::Accelerate));
        } else {
            assert!(GemmLib::find("accelerate").is_err());
        }
        let e = GemmLib::find("-L/x -lopenblas").unwrap_err();
        assert!(e.starts_with("expected auto, portable"), "{e}");
        let lib = Cblas {
            name: "openblas".into(),
            dir: Some("/opt/lib".into()),
            threads: Some(LibThreads::OpenBlas),
        };
        assert_eq!(
            GemmLib::Cblas(lib).flags(),
            [
                "-DFRUGL_GEMM_CBLAS",
                "-DFRUGL_CBLAS_OPENBLAS",
                "-L/opt/lib",
                "-lopenblas"
            ]
        );
    }

    /// A library with only what the probe calls: `cblas_sgemm` and, with
    /// `-DWITH_BLIS`, the function that sets BLIS to one thread.
    #[cfg(target_os = "linux")]
    const LIBRARY: &str = "\
#include <stddef.h>
void cblas_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a,
                 int lda, const float *b, int ldb, float beta, float *c, int ldc)
{
    int i, j, p;
    (void)order;
    for (i = 0; i < m; i++)
        for (j = 0; j < n; j++) {
            float sum = 0;
            for (p = 0; p < k; p++)
                sum += (ta == 112 ? a[p * lda + i] : a[i * lda + p]) *
                       (tb == 112 ? b[j * ldb + p] : b[p * ldb + j]);
            c[i * ldc + j] = alpha * sum + beta * c[i * ldc + j];
        }
}
#if defined(WITH_BLIS)
void bli_thread_set_num_threads(ptrdiff_t n)
{
    (void)n;
}
#endif
";

    /// One run of the probe finds the function that sets a library to one
    /// thread, or that the library has none, as the runs with one function
    /// each do.
    #[cfg(target_os = "linux")]
    #[test]
    fn one_probe_finds_the_thread_function_of_a_library() {
        let dir = new_temp_dir("probe").unwrap();
        std::fs::write(dir.join("library.c"), LIBRARY).unwrap();
        let run = |program: &str, args: &[&str]| {
            let out = Command::new(program).current_dir(&dir).args(args).output();
            out.is_ok_and(|o| o.status.success())
        };
        let built = [("with", "-DWITH_BLIS"), ("plain", "-DPLAIN")]
            .iter()
            .all(|(name, flag)| {
                let object = format!("{name}.o");
                run(CC, &["-std=c99", "-c", "library.c", flag, "-o", &object])
                    && run("ar", &["rcs", &format!("lib{name}.a"), &object])
            });
        if !built {
            let _ = std::fs::remove_dir_all(&dir);
            let required = std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1");
            assert!(!required, "FRUGL_REQUIRE_TOOLS=1 requires `cc` and `ar`");
            eprintln!("skipped, no `cc` or `ar` found");
            return;
        }
        let lib = |name: &str, threads| Cblas {
            name: name.to_string(),
            dir: Some(dir.display().to_string()),
            threads,
        };
        let blis = Some(LibThreads::Blis);
        assert_eq!(probe_in(&dir, &lib("with", None), true), Ok(blis));
        assert_eq!(probe_in(&dir, &lib("plain", None), true), Ok(None));
        assert_eq!(probe_in(&dir, &lib("with", blis), false), Ok(blis));
        assert_eq!(probe_in(&dir, &lib("plain", None), false), Ok(None));
        assert!(probe_in(&dir, &lib("plain", blis), false).is_err());
        assert!(probe_in(&dir, &lib("with", Some(LibThreads::OpenBlas)), false).is_err());
        assert!(probe_in(&dir, &lib("none", None), true).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Work that runs at the same time answers in the order of its items,
    /// and a panic in one piece is an error after the others end.
    #[test]
    fn work_at_once_answers_in_order_or_fails() {
        assert_eq!(at_once(&[1, 2, 3], |n| n * 2), Ok(vec![2, 4, 6]));
        assert_eq!(at_once(&[0; 0], |n| n * 2), Ok(Vec::new()));
        let ended = std::sync::atomic::AtomicUsize::new(0);
        let failed = at_once(&[1, 2, 3], |&n| {
            assert_ne!(n, 2, "the panic that this test expects");
            ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        assert_eq!(failed, Err("a thread panicked".to_string()));
        assert_eq!(ended.into_inner(), 2);
    }

    /// A CBLAS library that one run found is what the next run remembers,
    /// each request has its own answer and an answer without a library
    /// forgets the one before.
    #[test]
    fn a_found_library_is_remembered_until_none_is_found() {
        let dir = new_temp_dir("remember").unwrap();
        let cache = dir.join("cache");
        assert_eq!(GemmLib::recall(&cache, "auto"), None);
        let libs = [
            (Some("/opt/lib"), Some(LibThreads::OpenBlas)),
            (None, Some(LibThreads::Blis)),
            (None, None),
        ];
        for (lib_dir, threads) in libs {
            let lib = GemmLib::Cblas(Cblas {
                name: "openblas".into(),
                dir: lib_dir.map(String::from),
                threads,
            });
            lib.keep(&cache, "auto");
            assert_eq!(GemmLib::recall(&cache, "auto"), Some(lib.clone()));
            assert_eq!(GemmLib::recall(&cache, ""), Some(lib));
            assert_eq!(GemmLib::recall(&cache, "blis"), None);
        }
        GemmLib::Portable.keep(&cache, "auto");
        assert_eq!(GemmLib::recall(&cache, "auto"), None);
        // A file that is not an answer is none.
        for text in [
            "",
            "openblas\n",
            "open blas\n\n\n",
            "openblas\n\nmkl\n",
            "a\n\n\nb\n",
        ] {
            std::fs::write(cache.join("blas-auto"), text).unwrap();
            assert_eq!(GemmLib::recall(&cache, "auto"), None, "{text:?}");
        }
        assert_eq!(GemmLib::recall(&cache, "-L/x -lopenblas"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A library that does not exist is an error when asked for by name
    /// and `auto` never fails.
    #[test]
    fn a_missing_library_fails_only_when_named() {
        if !Command::new(CC)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            eprintln!("skipped, no `cc` found");
            return;
        }
        let e = GemmLib::find("frugl_no_such_blas").unwrap_err();
        assert!(
            e.starts_with("cannot link with -lfrugl_no_such_blas"),
            "{e}"
        );
        assert!(GemmLib::find("auto").is_ok());
    }
}
