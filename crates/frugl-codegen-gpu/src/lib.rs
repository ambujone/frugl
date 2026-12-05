//! GPU backend: runs the kernels of a [`KernelProgram`] that the GPU
//! supports with Metal, and the others with the C backend.
//!
//! The output is the C backend's files with those kernels left out, plus a
//! generated Objective-C host, `<name>_metal.m`, and the fixed header
//! `frugl_mtl.h`. The host embeds the kernels as Metal source, compiles
//! them when the first step runs and dispatches them on the caller's arena
//! without copying it. So the model has the C backend's API and arena
//! layout, and its params start with the same bits. Build all `.c` and `.m`
//! files with `cc` and [`FLAGS`].
//!
//! The GPU runs parallel loop kernels whose passes store each element at
//! most once, never accumulate into memory and never store through a
//! runtime index. A kernel with one pass and no reductions runs one thread
//! per element. Any other runs a fixed number of threads per outer
//! iteration, which split the inner iterations of each pass and combine
//! their reductions in a fixed order. Every other kernel runs as its C
//! function between GPU command buffers.

mod metal;

use frugl_codegen_c::{CSource, CgError, Options, addresses, emit_external};
use frugl_sched::{Access, Inst, Kernel, KernelBody, KernelProgram, Layout, LoopNest};

/// The fixed host header included by every generated `<name>_metal.m`.
pub const HOST: &str = include_str!("frugl_mtl.h");

/// Compiler and linker flags for the generated files, besides the C
/// backend's.
pub const FLAGS: &[&str] = &[
    "-fobjc-arc",
    "-framework",
    "Metal",
    "-framework",
    "Foundation",
];

/// Threads per threadgroup of every kernel, `FRUGL_MTL_GROUP` in the host.
const GROUP: usize = 256;

/// Threads per simdgroup. The host fails if a device runs another width.
const SIMD: usize = 32;

/// Emits the model for `p` with buffers placed by `layout`.
pub fn emit(p: &KernelProgram, layout: &Layout, opts: &Options) -> Result<CSource, CgError> {
    let addr = addresses(p, layout);
    let launches = launches(p, &addr);
    let gpu: Vec<bool> = launches.iter().map(Option::is_some).collect();
    let mut src = emit_external(p, layout, opts, &gpu)?;
    let host = metal::host(p, &addr, &opts.name, &launches);
    src.files.push(("frugl_mtl.h".into(), HOST.into()));
    src.files.push((format!("{}_metal.m", opts.name), host));
    Ok(src)
}

/// Whether each kernel of `p` runs on the GPU.
pub fn on_gpu(p: &KernelProgram, layout: &Layout) -> Vec<bool> {
    launches(p, &addresses(p, layout))
        .iter()
        .map(Option::is_some)
        .collect()
}

/// How a GPU kernel maps the iterations of a loop kernel to threads.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Launch {
    /// One thread per iteration of its only pass.
    Elementwise,
    /// `threads` threads per outer iteration, a power of two from 32 to
    /// 256. They split the inner iterations of each pass, thread `j`
    /// running iterations `j`, `j + threads`, ... in order.
    Rows { threads: usize },
}

impl Launch {
    /// Threadgroups to dispatch for `l`.
    fn groups(self, l: &LoopNest) -> usize {
        let rows: usize = l.outer.iter().product();
        match self {
            Launch::Elementwise => (rows * inner(l, 0)).div_ceil(GROUP),
            Launch::Rows { threads } => rows.div_ceil(GROUP / threads),
        }
        .max(1)
    }
}

fn launches(p: &KernelProgram, addr: &[usize]) -> Vec<Option<Launch>> {
    p.kernels.iter().map(|k| launch(p, addr, k)).collect()
}

/// Iterations of pass `i` of `l` per outer iteration.
fn inner(l: &LoopNest, i: usize) -> usize {
    l.passes[i].inner.iter().product()
}

/// How `k` runs on the GPU, or `None` if it runs in C.
///
/// Outer iterations must be independent, which a parallel kernel promises
/// and a kernel with one outer iteration is. Inner iterations of a pass
/// run on different threads, so each store of a pass must reach a
/// different element on every iteration, without a runtime index or
/// accumulation, and a load of memory that the same pass stores must read
/// the element its own iteration writes. Threads of an outer iteration
/// wait for each other between passes, so a pass may read anything
/// earlier passes stored. A runtime index is checked, but a load through
/// one must not read memory the kernel stores.
fn launch(p: &KernelProgram, addr: &[usize], k: &Kernel) -> Option<Launch> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let bytes = |a: &Access| {
        let b = p.buffer(a.buf);
        (addr[a.buf.index()], addr[a.buf.index()] + b.bytes())
    };
    let overlap = |a: &Access, b: &Access| {
        let ((lo, hi), (blo, bhi)) = (bytes(a), bytes(b));
        lo < bhi && blo < hi
    };
    // The byte address of the element, as offset and strides.
    let affine = |a: &Access| {
        let size = p.buffer(a.buf).dtype.size() as isize;
        let base = addr[a.buf.index()] as isize + a.offset * size;
        (base, a.strides.iter().map(|s| s * size).collect::<Vec<_>>())
    };
    let stores: Vec<(usize, &Access)> = l
        .passes
        .iter()
        .enumerate()
        .flat_map(|(i, pass)| pass.stores.iter().map(move |s| (i, &s.access)))
        .collect();
    let rows: usize = l.outer.iter().product();
    let ok = (l.parallel || rows == 1)
        && l.passes.iter().enumerate().all(|(i, pass)| {
            let extents = [&l.outer[..], &pass.inner[..]].concat();
            pass.stores.iter().all(|s| {
                !s.accumulate && s.access.index.is_none() && one_to_one(&s.access.strides, &extents)
            }) && pass.insts.iter().all(|(_, inst)| {
                let Inst::Load(a) = inst else { return true };
                stores.iter().all(|&(j, s)| {
                    !overlap(a, s) || a.index.is_none() && (j != i || affine(a) == affine(s))
                })
            })
        });
    if !ok {
        return None;
    }
    let max = u32::MAX as usize;
    let widest = (0..l.passes.len()).map(|i| inner(l, i)).max().unwrap_or(1);
    if let [pass] = &l.passes[..]
        && pass.reductions.is_empty()
    {
        return (rows.checked_mul(widest)? <= max).then_some(Launch::Elementwise);
    }
    let threads = widest.next_power_of_two().clamp(SIMD, GROUP);
    (widest <= max && rows.checked_mul(GROUP)? <= max).then_some(Launch::Rows { threads })
}

/// True if no two iterations over `extents` reach the same element with
/// `strides`.
fn one_to_one(strides: &[isize], extents: &[usize]) -> bool {
    let mut dims: Vec<(usize, usize)> = strides
        .iter()
        .zip(extents)
        .filter(|(_, e)| **e > 1)
        .map(|(s, e)| (s.unsigned_abs(), *e))
        .collect();
    dims.sort();
    let mut span = 0;
    dims.iter().all(|&(s, e)| {
        let ok = s > span;
        span += s * (e - 1);
        ok
    })
}
