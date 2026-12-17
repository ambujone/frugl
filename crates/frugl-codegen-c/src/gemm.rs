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

use crate::CC;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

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
/// `frugl_rt.h` does.
const PROBE: &str = "\
#include <stddef.h>
void cblas_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a,
                 int lda, const float *b, int ldb, float beta, float *c, int ldc);
void openblas_set_num_threads(int n);
void bli_thread_set_num_threads(ptrdiff_t n);
int main(void)
{
    float a[6] = {1, 2, 3, 4, 5, 6}, b[6] = {1, 0, 2, 1, 0, 3}, c[4] = {1, 1, 1, 1};
    float d[4] = {0, 0, 0, 0};
#if defined(FRUGL_CBLAS_OPENBLAS)
    openblas_set_num_threads(1);
#elif defined(FRUGL_CBLAS_BLIS)
    bli_thread_set_num_threads(1);
#endif
    cblas_sgemm(101, 111, 112, 2, 2, 3, 2.0f, a, 3, b, 3, 1.0f, c, 2);
    cblas_sgemm(101, 112, 111, 2, 2, 2, 1.0f, a, 3, b, 3, 0.0f, d, 2);
    return !(c[0] == 15 && c[1] == 21 && c[2] == 33 && c[3] == 45 && d[0] == 5 && d[1] == 0 &&
             d[2] == 7 && d[3] == 0);
}
";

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
        static FOUND: OnceLock<Result<GemmLib, String>> = OnceLock::new();
        FOUND
            .get_or_init(|| {
                let request = std::env::var(BLAS_VAR).unwrap_or_default();
                GemmLib::find(&request).map_err(|e| format!("{BLAS_VAR}={request}: {e}"))
            })
            .clone()
    }

    /// The GEMM that `request`, a value of `FRUGL_BLAS`, asks for.
    pub fn find(request: &str) -> Result<GemmLib, String> {
        match request {
            "" | "auto" if cfg!(target_os = "macos") => Ok(GemmLib::Accelerate),
            "" | "auto" => {
                let found = CANDIDATES.iter().find_map(|name| probe(name).ok());
                Ok(found.map_or(GemmLib::Portable, GemmLib::Cblas))
            }
            "portable" => Ok(GemmLib::Portable),
            "accelerate" if cfg!(target_os = "macos") => Ok(GemmLib::Accelerate),
            "accelerate" => Err("Accelerate needs macOS".into()),
            name => {
                let ok = |c: char| c.is_ascii_alphanumeric() || "_-.+".contains(c);
                if !name.chars().all(ok) {
                    return Err(
                        "expected auto, portable, accelerate or a library name such as openblas"
                            .into(),
                    );
                }
                probe(name).map(GemmLib::Cblas)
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
/// without linking it into its prefix.
fn probe(name: &str) -> Result<Cblas, String> {
    static PROBES: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "frugl-blas-{}-{}",
        std::process::id(),
        PROBES.fetch_add(1, Ordering::Relaxed)
    ));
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
        let mut lib = Cblas {
            name: name.to_string(),
            dir: lib_dir,
            threads: None,
        };
        match probe_in(&dir, &lib) {
            Ok(()) => {
                // Only the library's own function links and runs.
                lib.threads = [LibThreads::OpenBlas, LibThreads::Blis]
                    .into_iter()
                    .find(|&t| {
                        let with = Cblas {
                            threads: Some(t),
                            ..lib.clone()
                        };
                        probe_in(&dir, &with).is_ok()
                    });
                first = Some(Ok(lib));
                break;
            }
            Err(e) => first = first.or(Some(Err(e))),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    first.unwrap()
}

fn probe_in(dir: &Path, lib: &Cblas) -> Result<(), String> {
    let io = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::create_dir_all(dir).map_err(io)?;
    std::fs::write(dir.join("probe.c"), PROBE).map_err(io)?;
    let exe = dir.join("probe");
    let out = Command::new(CC)
        .current_dir(dir)
        .args(["-std=c99", "probe.c", "-o"])
        .arg(&exe)
        .args(&GemmLib::Cblas(lib.clone()).flags()[1..])
        .output()
        .map_err(|e| format!("cannot run `{CC}`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let why = stderr.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        return Err(format!("cannot link with -l{}: {}", lib.name, why.trim()));
    }
    match Command::new(&exe).output() {
        Ok(o) if o.status.success() => Ok(()),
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
