//! Kernels that do not wait for each other run in one launch.
//!
//! The step that generates a token launches a kernel for each product and
//! each small loop of a layer, and a GPU that waits for one launch to end
//! before the next starts is idle in between. The program says which bytes
//! every kernel touches, so those that do not depend on each other are known
//! before the run, such as the two matrices of a gated MLP. They become one
//! function, whose first blocks run the one and whose next blocks run the
//! other.

use crate::kernel::{GUARD, Kernel};
use frugl_sched::Touch;
use std::collections::BTreeMap;
use std::fmt::Write;

/// The shared memory that a GPU has for a block, in bytes.
const SHARED: usize = 48 << 10;

/// A launch of a step.
pub struct Part {
    /// The lines of the step before the launch.
    pub lines: String,
    pub kernel: Kernel,
    pub touch: Touch,
    /// True if the kernel checks a runtime index.
    pub indexed: bool,
}

/// `parts` in fewer launches, each with the lines before it. A step may
/// only have comments between them.
///
/// The level of a kernel is the length of the longest chain of kernels that
/// have to run before it. The levels run in order, and those of one level
/// with blocks of the same size share a launch.
pub fn together(parts: Vec<Part>) -> Vec<(String, Kernel)> {
    let mut levels: Vec<usize> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        // A kernel that reads the step status runs before or after one that
        // sets it, so that all of its threads read the same.
        let status = |a: &Part, b: &Part| a.indexed && b.kernel.text.contains(GUARD);
        let waits = |o: &Part| part.touch.after(&o.touch) || status(part, o) || status(o, part);
        let before = (parts[..i].iter().zip(&levels)).filter(|(o, _)| waits(o));
        levels.push(before.map(|(_, &level)| level + 1).max().unwrap_or(0));
    }
    let mut launches: BTreeMap<_, Vec<(String, Vec<Kernel>)>> = BTreeMap::new();
    for (part, level) in parts.into_iter().zip(levels) {
        let same = launches.entry((level, part.kernel.block)).or_default();
        let room = SHARED.saturating_sub(shared(&part.kernel));
        let fits = |l: &&mut (String, Vec<Kernel>)| l.1.iter().map(shared).sum::<usize>() <= room;
        match same.last_mut().filter(fits) {
            Some((lines, kernels)) => {
                *lines += &part.lines;
                kernels.push(part.kernel);
            }
            None => same.push((part.lines, vec![part.kernel])),
        }
    }
    (launches.into_values().flatten())
        .map(|(lines, mut kernels)| match kernels.len() {
            1 => (lines, kernels.remove(0)),
            _ => (lines, one(kernels)),
        })
        .collect()
}

/// The most shared memory that a block of `k` takes, in bytes. An array
/// whose length is not one number counts as all there is.
fn shared(k: &Kernel) -> usize {
    let arrays = (k.text.lines()).filter_map(|l| l.trim().strip_prefix("FRUGL_SHARED "));
    let bytes = |a: &str| {
        let n = a.split(['[', ']']).nth(1)?.parse::<usize>().ok()?;
        Some(n * if a.starts_with("float ") { 4 } else { 8 })
    };
    arrays.map(|a| bytes(a).unwrap_or(SHARED)).sum()
}

/// The kernel whose blocks run those of `kernels` one after another.
fn one(kernels: Vec<Kernel>) -> Kernel {
    let (mut args, mut body, mut offsets) = (String::new(), String::new(), Vec::new());
    let mut grid = 0;
    for k in &kernels {
        // Without its braces, as only a kernel ends in a line with just one.
        let (_, inside) = k.text.split_once("\n{\n").expect("a kernel has a body");
        let inside = inside.strip_suffix("}\n").expect("a body has an end");
        let from = offsets.len();
        // The names that the body has for its offsets.
        let names: String = (0..k.offsets.len())
            .map(|i| format!("        long o{i} = p{};\n", from + i))
            .collect();
        for i in 0..k.offsets.len() {
            write!(args, ", long p{}", from + i).unwrap();
        }
        let (other, blocks) = match grid {
            0 => ("", "blockIdx.x".to_string()),
            _ => ("else ", format!("(blockIdx.x - {grid}u)")),
        };
        let text = inside.replace("blockIdx.x", &blocks);
        // The emulation runs the function once for each phase.
        let phase = if k.phases == 1 { "FRUGL_PHASE(0) " } else { "" };
        grid += k.grid;
        write!(
            body,
            "    {other}if (blockIdx.x < {grid}u) {{\n{names}    {phase}{{\n{text}    }}\n    }}\n"
        )
        .unwrap();
        offsets.extend(&k.offsets);
    }
    Kernel {
        text: format!("(uint8_t *A_{args})\n{{\n{body}}}\n"),
        offsets,
        grid,
        block: kernels[0].block,
        phases: kernels.iter().map(|k| k.phases).max().unwrap_or(1),
    }
}
