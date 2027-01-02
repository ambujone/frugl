//! Reading the program or the graph that a command gets.

use crate::file_error;
use frugl_front::Module;
use frugl_ir::{Graph, text};
use frugl_train::Device;
use std::path::Path;

/// The text of the file at `path`.
pub fn source(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| file_error(Path::new(path), &e))
}

/// The source of the program at `path` and the program.
pub fn compile_source(path: &str) -> Result<(String, Module), String> {
    let src = source(path)?;
    match frugl_front::compile(&src) {
        Ok(m) => Ok((src, m)),
        Err(errs) => {
            eprint!("{}", frugl_front::render_all(&errs, path, &src));
            let s = if errs.len() == 1 { "" } else { "s" };
            Err(format!(
                "could not compile `{path}` ({} error{s})",
                errs.len()
            ))
        }
    }
}

pub fn compile(path: &str) -> Result<Module, String> {
    compile_source(path).map(|(_, m)| m)
}

/// A program to train, sample or export, which needs a train block.
pub fn program(path: &str) -> Result<(String, Module), String> {
    let (src, m) = compile_source(path)?;
    match m.train {
        Some(_) => Ok((src, m)),
        None => Err(format!("`{path}` has no train block")),
    }
}

/// The graph of the program or the `.fgir` file at `path`, for `cmd`.
pub fn load(cmd: &str, path: &str) -> Result<Graph, String> {
    if path.ends_with(".frugl") {
        return Ok(compile(path)?.graph);
    }
    if !path.ends_with(".fgir") {
        return Err(format!(
            "`{cmd}` needs a .frugl program or a .fgir graph, got `{path}`"
        ));
    }
    text::parse(&source(path)?).map_err(|e| format!("{path}:{e}"))
}

/// The graph at `path` as [`load`] reads it, to be run without gradients:
/// each `stop_gradient` passes its value through.
pub fn forward(cmd: &str, path: &str) -> Result<Graph, String> {
    let mut g = load(cmd, path)?;
    g.pass_stop_gradients();
    Ok(g)
}

/// Prints the warnings of the compiler for program `m`, read from `src` at
/// `path`, and warns if its model sees what it has to guess or cannot learn
/// what it should.
pub fn warn(path: &str, src: &str, m: &Module) {
    for d in &m.warnings {
        eprint!("{}", d.render_warning(path, src));
    }
    if let Some(d) = frugl_train::peek(m, src) {
        eprint!("{}", d.render_warning(path, src));
    }
    for d in frugl_train::doubts(m) {
        eprint!("{}", d.render_warning(path, src));
    }
}

/// The weights that a training step of `m` on `device` keeps its frozen
/// params in: `given` by `--weights`, or as the program's `store DTYPE for
/// frozen` says, or in bf16. A CUDA step multiplies in f16, by f16 weights
/// as they are stored and by bf16 ones after unpacking them, so there the
/// default is f16.
pub fn step_weights(
    given: Option<frugl_train::Weights>,
    m: &Module,
    device: Device,
) -> frugl_train::Weights {
    let stores = m.train.as_ref().is_some_and(|t| t.frozen_dtype.is_some());
    given.unwrap_or_else(|| match device {
        Device::Cuda if !stores => frugl_train::Weights::F16,
        _ => frugl_train::Weights::of(m),
    })
}

/// The training step of program `m` at `path`, its train block and its
/// optimizer. The step stores frozen params as `weights`. `part` names a further
/// graph of the step, which comes in its place.
pub fn training_step(
    path: &str,
    m: Module,
    weights: frugl_train::Weights,
    part: Option<&str>,
) -> Result<(Graph, frugl_front::Train, frugl_front::Step), String> {
    if m.train.is_none() {
        return Err(format!("`{path}` has no train block"));
    }
    if m.step.is_none() {
        return Err(format!("`{path}` selects no optimizer"));
    }
    let step = frugl_train::graph(&m, weights, part).map_err(|e| format!("{path}: {e}"))?;
    let (Some(t), Some(s)) = (m.train, m.step) else {
        unreachable!("both are there")
    };
    Ok((step, t, s))
}

/// The directory that a program's file names are relative to.
pub fn program_dir(path: &str) -> &Path {
    Path::new(path).parent().unwrap_or(Path::new("."))
}
