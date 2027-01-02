//! The frugl language front end.
//!
//! [`compile`] turns `.frugl` source into Graph IR: it parses the program,
//! checks names, shape variables, shapes and dtypes, and lowers the `train`
//! block's loss into a forward [`frugl_ir::Graph`]. Calls are monomorphised
//! and inlined and static loops are unrolled, so the graph has no calls or
//! loops. Every node carries an [`frugl_ir::Origin`] with its source span
//! (file 0), a scope path such as `fwd/forward/l1/gelu`, the index of the
//! outermost loop iteration it belongs to and its phase.
//!
//! The optimizer's `step` is lowered separately, as a per-parameter
//! template ([`Step`]) for autodiff to instantiate.

mod ast;
mod axes;
mod check;
mod diag;
mod fmt;
mod idiom;
mod k4;
mod kept;
mod lex;
mod lower;
mod near;
mod num;
mod parse;
mod parts;
mod print;
mod shrink;
mod torch;
mod train;

pub use ast::*;
pub use check::{Analysis, Function, tensor_names};
pub use diag::{Diagnostic, Note, Span, line_col, render_all};
pub use fmt::format;
pub use k4::LOW;
pub use kept::KEEP;
pub use lower::Value;
pub use near::edit_distance;
pub use parse::{RESERVED, STACK, parse};
pub use parts::PARTS;
pub use print::print;
pub use shrink::{Number, numbers, shrink, with_numbers, work};
pub use torch::Torch;
pub use train::{
    EXCEPT_NOTE, Eval, Group, Grpo, LOG, MOST_STEPS, Module, Part, Step, Train, When, parse_budget,
    parse_size,
};

/// Parses and compiles a program, which can use the [`PARTS`]. On failure,
/// returns every error found.
pub fn compile(src: &str) -> Result<Module, Vec<Diagnostic>> {
    compile_program(src, parse(src).map_err(|d| vec![d])?)
}

/// Checks a program that is still being typed: what is wrong with it and the
/// value of each expression that has one.
pub fn analyze(src: &str) -> Analysis {
    let (prog, syntax) = parse::recover(src);
    check::analyze(src, parts::add(prog), syntax)
}

/// Compiles a program parsed from `src`, as [`compile`] does.
pub fn compile_program(src: &str, prog: Program) -> Result<Module, Vec<Diagnostic>> {
    check::compile(src, &parts::add(prog))
}

/// Writes the model of a program as a `model.py` for PyTorch: its functions,
/// its loops, its names and its comments, with an `nn.Module` for the model.
/// `file` is the name of the program.
pub fn torch(src: &str, file: &str) -> Result<Torch, Vec<Diagnostic>> {
    let prog = parts::add(parse(src).map_err(|d| vec![d])?);
    torch::write(src, &check::analyze(src, prog, Vec::new()), file)
}

/// Parses a program and compiles its function `name` on its own, as a graph
/// whose inputs are the function's tensor parameters. The program needs no
/// `train` block. This is how a part of a model that never trains alone
/// runs, such as the one that reads pictures.
pub fn compile_fn(src: &str, name: &str) -> Result<Function, Vec<Diagnostic>> {
    let prog = parts::add(parse(src).map_err(|d| vec![d])?);
    check::compile_fn(src, &prog, name)
}
