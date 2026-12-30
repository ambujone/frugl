//! Steps that run on frugl's own kernels, for a computer without a C
//! compiler.

use crate::sys;
use frugl_codegen_c::{BLAS_VAR, Cblas, GemmLib, LibThreads};
use frugl_kernels::{Blas, Sgemm, Step};
use frugl_sched::{KernelProgram, Layout};
use std::ffi::{CStr, c_int, c_void};
use std::path::Path;
use std::sync::OnceLock;

/// The programs of a trainer or a sampler, ready to run, and what multiplies
/// their matrices, for a key.
pub(crate) struct Programs(Vec<(&'static str, Program)>, pub String);

pub(crate) struct Program {
    pub step: Step,
    /// The size of the arena that it needs.
    pub arena_bytes: usize,
}

impl Programs {
    /// The `models`, each a name, a program and its memory layout, on
    /// `threads` threads, with the matrix product of `blas` if there is one.
    pub fn new(
        models: &[(&'static str, &KernelProgram, &Layout)],
        threads: usize,
        blas: Option<Blas>,
    ) -> Programs {
        let program = |&(name, p, layout): &(_, &KernelProgram, &Layout)| {
            let addr = frugl_codegen_c::addresses(p, layout);
            let program = Program {
                step: Step::new(p, &addr, threads, blas),
                arena_bytes: frugl_codegen_c::arena_bytes(p, layout) as usize,
            };
            (name, program)
        };
        let matrices = match blas {
            Some(_) => format!("{:?} {:?}", gemm().map(|g| g.0), CONFIG.get()),
            None => "portable".into(),
        };
        Programs(models.iter().map(program).collect(), matrices)
    }

    pub fn get(&self, name: &str) -> Result<&Program, String> {
        (self.0.iter().find(|p| p.0 == name).map(|p| &p.1))
            .ok_or_else(|| format!("internal error: there is no program `{name}`"))
    }
}

/// The matrix product that `FRUGL_BLAS` asks for, or Accelerate or OpenBLAS
/// if this computer has it. Without one the steps use frugl's own. The
/// answer is found once per process.
pub(crate) fn gemm() -> Result<(GemmLib, Option<Blas>), String> {
    static FOUND: OnceLock<Result<(GemmLib, Option<Blas>), String>> = OnceLock::new();
    let find = || {
        let request = std::env::var(BLAS_VAR).unwrap_or_default();
        find(&request).map_err(|e| format!("{BLAS_VAR}={request}: {e}"))
    };
    FOUND.get_or_init(find).clone()
}

fn find(request: &str) -> Result<(GemmLib, Option<Blas>), String> {
    let own = (GemmLib::Portable, None);
    let auto = matches!(request, "" | "auto");
    if request == "portable" || auto && cfg!(windows) {
        return Ok(own);
    }
    if cfg!(target_os = "macos") {
        return match request {
            "" | "auto" => Ok(accelerate().unwrap_or(own)),
            "accelerate" => accelerate(),
            _ => Err("without a C compiler write accelerate or portable".into()),
        };
    }
    match request {
        "" | "auto" => {
            let found = ["openblasp", "openblas"].map(openblas);
            Ok(found.into_iter().find_map(Result::ok).unwrap_or(own))
        }
        "openblas" | "openblasp" if cfg!(target_os = "linux") => openblas(request).map_err(|e| {
            format!(
                "{e}. Install OpenBLAS (libopenblas-dev on Debian and Ubuntu) or write portable"
            )
        }),
        _ if cfg!(target_os = "linux") => {
            Err("without a C compiler write openblas or portable".into())
        }
        _ => Err("without a C compiler write portable".into()),
    }
}

/// The matrix product of macOS, which runs threads of its own.
fn accelerate() -> Result<(GemmLib, Option<Blas>), String> {
    let path = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
    // SAFETY: the framework of the system is sound to load. Its functions
    // have the types of its headers. The first name is the one that the C of
    // frugl calls, which macOS has from 13.3 on.
    unsafe {
        let lib = sys::open(Path::new(path))?;
        let f = sys::symbol(lib, c"cblas_sgemm$NEWLAPACK")
            .or_else(|_| sys::symbol(lib, c"cblas_sgemm"))?;
        let sgemm = std::mem::transmute::<*mut c_void, Sgemm>(f);
        let blas = Blas {
            sgemm,
            threaded: true,
        };
        checked(GemmLib::Accelerate, blas)
    }
}

/// What the OpenBLAS that was found says of its version and its kernels.
static CONFIG: OnceLock<String> = OnceLock::new();

/// The words of an `openblas_get_config`.
///
/// # Safety
///
/// `config` must be that function of a library that stays open.
pub(crate) unsafe fn config(config: *mut c_void) -> String {
    // SAFETY: the function has this type and gives a string that stays.
    unsafe {
        let config = std::mem::transmute::<*mut c_void, extern "C" fn() -> *const i8>(config);
        CStr::from_ptr(config().cast())
            .to_string_lossy()
            .into_owned()
    }
}

/// The OpenBLAS that Linux finds under `name`. It is set to one thread, as
/// the threads of a step call it.
fn openblas(name: &str) -> Result<(GemmLib, Option<Blas>), String> {
    // SAFETY: OpenBLAS is sound to load, and its functions have these types.
    unsafe {
        // The second name is there only with the files for a compiler.
        let lib = sys::open(Path::new(&format!("lib{name}.so.0")))
            .or_else(|e| sys::open(Path::new(&format!("lib{name}.so"))).map_err(|_| e))?;
        let config = config(sys::symbol(lib, c"openblas_get_config")?);
        if CONFIG.get_or_init(|| config).contains("USE64BITINT") {
            return Err("frugl needs an OpenBLAS with 32-bit integers".into());
        }
        let threads = sys::symbol(lib, c"openblas_set_num_threads")?;
        std::mem::transmute::<*mut c_void, extern "C" fn(c_int)>(threads)(1);
        let sgemm = sys::symbol(lib, c"cblas_sgemm")?;
        let blas = Blas {
            sgemm: std::mem::transmute::<*mut c_void, Sgemm>(sgemm),
            threaded: false,
        };
        let lib = Cblas {
            name: name.into(),
            dir: None,
            threads: Some(LibThreads::OpenBlas),
        };
        checked(GemmLib::Cblas(lib), blas)
    }
}

/// `blas` if a small product with it is right.
///
/// # Safety
///
/// Its function is a `cblas_sgemm`.
unsafe fn checked(lib: GemmLib, blas: Blas) -> Result<(GemmLib, Option<Blas>), String> {
    let a = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [1f32, 0.0, 2.0, 1.0, 0.0, 3.0];
    let mut c = [1f32; 4];
    let (a, b, to) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    // SAFETY: A and B have 2 rows of 3 and C 2 rows of 2.
    unsafe { (blas.sgemm)(101, 111, 112, 2, 2, 3, 2.0, a, 3, b, 3, 1.0, to, 2) };
    match c == [15.0, 21.0, 33.0, 45.0] {
        true => Ok((lib, Some(blas))),
        false => Err("its matrix product is wrong".into()),
    }
}
