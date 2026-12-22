//! C99 backend: emits a [`KernelProgram`] placed by a [`Layout`] as a header,
//! a source file and the shared runtime header `frugl_rt.h`.
//!
//! The generated model lives in one caller-supplied arena of
//! `<name>_arena_bytes()` bytes: a 64-byte header holding the step status,
//! then the persistent arena (params and optimizer state), then the transient
//! arena (inputs, scalars and every value of the step). Every buffer address
//! is a constant offset into it. Each kernel becomes a `static` function
//! that takes the offsets of its buffers, and kernels that run the same
//! loops on other buffers share one, so the C compiler has less to compile.
//! `<name>_step` copies the inputs into the arena, runs the kernels in
//! order and returns the loss. With [`Options::split`], the functions of a
//! large model are split over several files, so that several compilers can
//! build it at once.

mod emit;
pub mod expr;
mod gemm;
mod main_driver;
mod private_dir;

pub use emit::comment_safe;
pub use gemm::{BLAS_VAR, Cblas, GemmLib, LibThreads};
pub use private_dir::{create_private_dir_all, new_temp_dir};

use frugl_sched::{Kernel, KernelBody, KernelProgram, Layout};
use std::fmt;

/// The program that compiles the generated C. On Windows it is clang with
/// the MinGW-w64 headers, under a name that no other compiler has. GCC
/// crashes there with AVX, since it does not align vectors on the stack
/// (GCC bug 54412), and MSVC has no pthreads.
pub const CC: &str = if cfg!(windows) {
    "x86_64-w64-mingw32-clang"
} else {
    "cc"
};

/// The runtime header included by every generated model.
pub const RUNTIME: &str = include_str!("frugl_rt.h");

#[derive(Clone, PartialEq, Debug)]
pub struct Options {
    /// Model name, used for file names and the API prefix. Must be a C
    /// identifier.
    pub name: String,
    /// Also emit `<name>_main.c`, a driver that runs steps from the command
    /// line.
    pub emit_main: bool,
    /// The values the driver gives scalars, by name, when neither `--feed`
    /// nor `--scalar` sets them. Other scalars are 0.
    pub driver_scalars: Vec<(String, DriverScalar)>,
    /// Split the kernels' functions into parts of at least this many bytes
    /// of C and about the same size, when there are at least two. `<name>.c` keeps
    /// the first, and the others go to `<name>_1.c`, `<name>_2.c` and so
    /// on, with `<name>_parts.h`. `None` keeps every kernel in `<name>.c`.
    pub split: Option<usize>,
}

/// A scalar's value in the driver when the command line does not set it.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum DriverScalar {
    /// The step number, counting from 1.
    Step,
    /// The low 24 bits of `--seed`, as `frugl_ir::dropout::run_seed`.
    Seed,
    Value(f64),
}

/// Generated files, as `(file name, contents)` pairs.
#[derive(Clone, PartialEq, Debug)]
pub struct CSource {
    pub files: Vec<(String, String)>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct CgError(pub String);

impl fmt::Display for CgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CgError {}

/// Emits C for `p` with buffers placed by `layout`.
pub fn emit(p: &KernelProgram, layout: &Layout, opts: &Options) -> Result<CSource, CgError> {
    emit_external(p, layout, opts, &vec![false; p.kernels.len()])
}

/// Emits C like [`emit`], but without the kernels `i` where `external[i]`
/// is true. The step runs each sequence of such kernels, `first` to
/// `end - 1`, by calling `void <name>_external(uint8_t *arena, int first,
/// int end)`, which another file must define. It must have finished them
/// when it returns and may report a failure in the step status.
pub fn emit_external(
    p: &KernelProgram,
    layout: &Layout,
    opts: &Options,
    external: &[bool],
) -> Result<CSource, CgError> {
    assert_eq!(external.len(), p.kernels.len());
    let in_f16 = |k: &Kernel| matches!(&k.body, KernelBody::Gemm(g) if g.factors.is_some());
    if p.kernels.iter().any(in_f16) || !p.refresh.is_empty() {
        return Err(CgError(
            "a GEMM of two f16 operands runs only on the CUDA backend".into(),
        ));
    }
    let model = emit::Model::new(p, layout, &opts.name, external);
    let mut files = host_files(&model, opts)?;
    files.splice(2..2, model.sources(opts.split));
    Ok(CSource { files })
}

/// `frugl_rt.h`, `<name>.h` and, with `emit_main`, `<name>_main.c`.
fn host_files(model: &emit::Model, opts: &Options) -> Result<Vec<(String, String)>, CgError> {
    let name = &opts.name;
    if !is_c_ident(name) {
        return Err(CgError(format!(
            "model name `{name}` is not a C identifier (letters, digits and `_`, not starting with a digit)"
        )));
    }
    let mut files = vec![
        ("frugl_rt.h".to_string(), RUNTIME.to_string()),
        (format!("{name}.h"), model.header()),
    ];
    if opts.emit_main {
        files.push((
            format!("{name}_main.c"),
            main_driver::main_c(name, &opts.driver_scalars),
        ));
    }
    Ok(files)
}

/// The files of a model for a backend that runs every kernel itself, such
/// as one whose arena lives on a GPU.
#[derive(Clone, PartialEq, Debug)]
pub struct HostSource {
    /// `frugl_rt.h`, `<name>.h` and, with `emit_main`, `<name>_main.c`.
    pub files: Vec<(String, String)>,
    /// C for the backend's own source file to include after `<name>.h`:
    /// the tables, `<name>_arena_bytes`, `<name>_create`,
    /// `<name>_create_uninit` and the typed `<name>_step`. The backend
    /// defines the rest of the API of `<name>.h`.
    pub source: String,
}

/// Emits the parts of [`emit`] that do not run kernels.
pub fn emit_host(
    p: &KernelProgram,
    layout: &Layout,
    opts: &Options,
) -> Result<HostSource, CgError> {
    let model = emit::Model::new(p, layout, &opts.name, &[]);
    Ok(HostSource {
        files: host_files(&model, opts)?,
        source: model.host_source(),
    })
}

/// The byte offset of every buffer from the start of the arena.
pub fn addresses(p: &KernelProgram, layout: &Layout) -> Vec<u64> {
    let model = emit::Model::new(p, layout, "", &[]);
    (0..p.buffers.len())
        .map(|i| model.addr(frugl_sched::BufferId(i as u32)))
        .collect()
}

/// What `<name>_arena_bytes` of the emitted model returns.
pub fn arena_bytes(p: &KernelProgram, layout: &Layout) -> u64 {
    emit::Model::new(p, layout, "", &[]).arena_bytes()
}

/// Turns an arbitrary string, such as a file stem, into a C identifier.
pub fn c_ident(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

fn is_c_ident(s: &str) -> bool {
    !s.is_empty() && c_ident(s) == s
}
