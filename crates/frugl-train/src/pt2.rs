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
mod task;

use archive::Archive;
use fold::Array;
use std::borrow::Cow;
use std::fs::File;
use std::path::Path;
use task::Task;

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

/// A tensor that the model takes: the first axis is the batch.
struct Input {
    name: String,
    /// `f32` or `i32`.
    kind: &'static str,
    shape: Vec<usize>,
}

impl Input {
    /// Whether the text `p` names it.
    fn is_in(&self, p: &Piece) -> bool {
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        matches!(p, Piece::Text(t) if t.split(|c| !word(c)).any(|w| w == self.name))
    }
}

/// The sizes that have a name in the program, where no other size can be taken
/// for them.
#[derive(Copy, Clone, Default)]
struct Sizes {
    batch: Option<usize>,
    context: Option<usize>,
    /// The size of the vectors between the layers.
    wide: Option<usize>,
}

/// The lines of a model.
#[derive(Default)]
struct Graph {
    inputs: Vec<Input>,
    sizes: Sizes,
    lines: Vec<Line>,
    params: Vec<Param>,
    /// The line with what the model gives.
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
    /// Reads the file of `torch.export.save`, a model with the name `from`. The program loads its weights from a file with the name `weights`.
    ///
    /// `asked` says what the model gives, for where its shape does not, and the
    /// batch and the context that the program gets where the model does not fix
    /// them.
    pub fn read(
        file: File,
        from: &str,
        weights: &str,
        asked: Option<(&str, [usize; 2])>,
    ) -> Result<Torch, String> {
        let mut archive = Archive::open(file)?;
        let graph = ops::graph(&mut archive)?;
        let from = from.replace(char::is_control, " ");
        let task = Task::of(&graph, asked.map(|a| a.0))?;
        let sizes = (asked.map(|a| a.1)).filter(|_| graph.sizes.batch.is_some());
        let program = rolled::program(&graph, task, &from, weights, sizes);
        let program = frugl_front::format(&program).unwrap_or(program);
        if let Err(e) = frugl_front::compile(&program) {
            let why = frugl_front::render_all(&e, "the program", &program);
            return Err(format!(
                "frugl wrote a program that it cannot read. This is a mistake in frugl, \
                 please report it with this text:\n{why}"
            ));
        }
        let mut params = graph.params;
        if let (Some(t), Some([_, new])) = (graph.sizes.context, sizes) {
            // A table of the places of a context is cut to the shorter one.
            for p in &mut params {
                if let Some(a) = &mut p.table {
                    let cut = |&d: &usize| if d == t { new } else { d };
                    p.shape = a.shape.iter().map(cut).collect();
                    *a = Array::new(&p.shape, |at| a.get(at));
                }
            }
        }
        Ok(Torch {
            program,
            archive,
            params,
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
                    Ok(Cow::Owned(match &p.table {
                        Some(t) => t.data.iter().map(|&v| v as f32).collect(),
                        None => {
                            let t = self.archive.tensor(&p.name).expect("checked above");
                            self.archive.read(t, |v| v as f32).expect("checked above")
                        }
                    }))
                }),
            })
            .collect();
        crate::write_file(out, |w| {
            let io = |e: std::io::Error| format!("{}: {}", out.display(), crate::io_message(&e));
            crate::safetensors::write(w, &[], &tensors).map_err(io)
        })
    }
}
