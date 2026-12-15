//! Merging of elementwise kernels, so that a step dispatches fewer kernels:
//! [`frugl_sched::merge`] with the kernels that Metal runs one thread per
//! iteration.

use crate::{GemmKernel, Launch, launch};
use frugl_sched::{Kernel, KernelBody, KernelProgram};

/// `p` with each run of mergeable kernels merged into one.
pub fn merge(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    frugl_sched::merge(p, addr, |k| elementwise(p, addr, k).is_some())
}

/// The loop extents of `k` if it runs one thread per iteration.
pub(crate) fn elementwise(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Option<Vec<usize>> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    (launch(p, addr, k, GemmKernel::Tiled) == Some(Launch::Elementwise))
        .then(|| [&l.outer[..], &l.passes[0].inner[..]].concat())
}
