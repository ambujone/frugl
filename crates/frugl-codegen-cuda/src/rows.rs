//! Joining of kernels over the same rows into one kernel with a block per
//! row, so that a step launches fewer kernels: [`frugl_sched::rows`] with the
//! way that CUDA runs each kernel.

use crate::{Launch, launch};
use frugl_sched::{KernelBody, KernelProgram, RowLaunch};

/// `p` with each run of kernels over the same rows joined into one.
pub fn rows(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    frugl_sched::rows(p, addr, |k| match &k.body {
        KernelBody::Loop(l) => match launch(p, addr, l) {
            Launch::Rows { threads, .. } => RowLaunch::Rows { threads },
            Launch::Elementwise => RowLaunch::Elementwise,
            _ => RowLaunch::Other,
        },
        _ => RowLaunch::Other,
    })
}
