//! Merging of elementwise kernels and joining of kernels over the same
//! rows, so that a step dispatches fewer kernels: [`frugl_sched::merge`] and
//! [`frugl_sched::rows`] with the way that Metal runs each kernel.

use crate::{GemmKernel, Launch, launch};
use frugl_sched::{Kernel, KernelBody, KernelProgram, RowLaunch};

/// `p` with each run of mergeable kernels merged into one.
pub fn merge(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    frugl_sched::merge(p, addr, |k| elementwise(p, addr, k).is_some())
}

/// `p` with each run of kernels over the same rows, such as those of a norm,
/// joined into one.
pub fn rows(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    frugl_sched::rows(p, addr, |k| match launch(p, addr, k, GemmKernel::Tiled) {
        Some(Launch::Rows { threads } | Launch::Columns { threads }) => RowLaunch::Rows { threads },
        Some(Launch::Elementwise) => RowLaunch::Elementwise,
        _ => RowLaunch::Other,
    })
}

/// The loop extents of `k` if it runs one thread per iteration.
pub(crate) fn elementwise(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Option<Vec<usize>> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    (launch(p, addr, k, GemmKernel::Tiled) == Some(Launch::Elementwise))
        .then(|| [&l.outer[..], &l.passes[0].inner[..]].concat())
}
