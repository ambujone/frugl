//! The frugl language front end.
//!
//! [`parse`] turns `.frugl` source into a syntax tree, and [`print`] prints
//! it back in canonical form.

mod ast;
mod diag;
mod lex;
mod parse;
mod print;

pub use ast::*;
pub use diag::{Diagnostic, Note, Span, line_col, render_all};
pub use parse::parse;
pub use print::print;
