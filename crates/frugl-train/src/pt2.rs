//! A program for a model that comes from PyTorch as a graph, written by
//! `torch.export.save`. Nothing of the model runs: the graph is JSON, and the
//! weights are raw bytes.
//!
//! [`ops`] writes each op of the graph as a line. [`rolled`] finds the layers,
//! which the graph repeats one after the other, and writes them as a loop.

mod archive;
mod fold;
mod ops;
mod rolled;

use archive::Archive;
use fold::Array;
use std::borrow::Cow;
use std::path::Path;

/// A piece of the text of a line.
#[derive(Clone, PartialEq, Debug)]
enum Piece {
    Text(String),
    /// The value of a line, in parentheses if it binds less than this.
    Line(usize, u8),
    Param(usize),
}

/// How tightly an operator binds: a sum, a product, a minus, a power and
/// whatever needs no parentheses.
const SUM: u8 = 0;
const PRODUCT: u8 = 1;
const MINUS: u8 = 2;
const POWER: u8 = 3;
const ATOM: u8 = 4;

#[derive(Clone, PartialEq, Debug)]
struct Expr {
    binds: u8,
    pieces: Vec<Piece>,
}

/// A value that a line computes.
#[derive(Clone, Debug)]
struct Line {
    expr: Expr,
    shape: Vec<usize>,
    /// The op in PyTorch, the module of the model that calls it and the
    /// variable that its code gives the value to.
    op: String,
    module: String,
    variable: String,
}

/// A tensor that the program reads.
struct Param {
    /// Its name in the model.
    name: String,
    shape: Vec<usize>,
    /// Its values, if frugl computed them.
    table: Option<Array>,
    /// Whether PyTorch gives it a gradient.
    trains: bool,
}

/// The lines of a model that reads tokens `[B, T]`.
struct Graph {
    tokens: String,
    batch: [usize; 2],
    lines: Vec<Line>,
    params: Vec<Param>,
    /// The line with the logits.
    out: usize,
    /// The functions that the lines call.
    functions: Vec<&'static str>,
    /// What a user should know, for the top of the program.
    notes: Vec<String>,
}

/// A model of PyTorch as a program and the weights it loads.
pub struct Torch {
    pub program: String,
    archive: Archive,
    params: Vec<Param>,
}

impl Torch {
    /// Reads the file of `torch.export.save` at `path`. The program loads its
    /// weights from a file with the name `weights`.
    pub fn read(path: &Path, weights: &str) -> Result<Torch, String> {
        let mut archive = Archive::open(path)?;
        let graph = ops::graph(&mut archive)?;
        let from = path.file_name().unwrap_or_default().to_string_lossy();
        let from = from.replace(char::is_control, " ");
        let program = rolled::program(&graph, &from, weights);
        let program = frugl_front::format(&program).unwrap_or(program);
        if let Err(e) = frugl_front::compile(&program) {
            let why = frugl_front::render_all(&e, "the program", &program);
            return Err(format!(
                "frugl wrote a program that it cannot read. This is a mistake in frugl, \
                 please report it with this text:\n{why}"
            ));
        }
        Ok(Torch {
            program,
            archive,
            params: graph.params,
        })
    }

    /// Writes the weights as safetensors to `out`.
    pub fn write_weights(&self, out: &Path) -> Result<(), String> {
        // Every tensor is read before the file is made.
        for p in self.params.iter().filter(|p| p.table.is_none()) {
            self.archive.check(self.archive.tensor(&p.name)?)?;
        }
        let tensors: Vec<_> = (self.params.iter())
            .map(|p| crate::safetensors::Out {
                name: p.name.clone(),
                shape: p.shape.clone(),
                data: Box::new(|| {
                    Cow::Owned(match &p.table {
                        Some(t) => t.data.iter().map(|&v| v as f32).collect(),
                        None => {
                            let t = self.archive.tensor(&p.name).expect("checked above");
                            self.archive.read(t, |v| v as f32).expect("checked above")
                        }
                    })
                }),
            })
            .collect();
        crate::write_file(out, |w| {
            let io = |e: std::io::Error| format!("{}: {}", out.display(), crate::io_message(&e));
            crate::safetensors::write(w, &[], &tensors).map_err(io)
        })
    }
}
