//! C99 backend: emits a [`KernelProgram`] placed by a [`Layout`] as a header,
//! a source file and the shared runtime header `frugl_rt.h`.
//!
//! The generated model lives in one caller-supplied arena of
//! `<name>_arena_bytes()` bytes: a 64-byte header holding the step status,
//! then the persistent arena (params and optimizer state), then the transient
//! arena (inputs, scalars and every value of the step). Every buffer address
//! is a constant offset into it. Each kernel becomes one `static` function,
//! and `<name>_step` copies the inputs into the arena, runs the kernels in
//! order and returns the loss.

mod emit;
mod main_driver;

use frugl_sched::{KernelProgram, Layout};
use std::fmt;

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
    let name = &opts.name;
    if !is_c_ident(name) {
        return Err(CgError(format!(
            "model name `{name}` is not a C identifier (letters, digits and `_`, not starting with a digit)"
        )));
    }
    let model = emit::Model::new(p, layout, name);
    let mut files = vec![
        ("frugl_rt.h".to_string(), RUNTIME.to_string()),
        (format!("{name}.h"), model.header()),
        (format!("{name}.c"), model.source()),
    ];
    if opts.emit_main {
        files.push((format!("{name}_main.c"), main_driver::main_c(name)));
    }
    Ok(CSource { files })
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
