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
//! The GPU runs elementwise kernels: parallel loop kernels with one pass
//! that reduces, accumulates and indexes nothing, with one thread per
//! element. Every other kernel runs as its C function between GPU command
//! buffers.

mod metal;

use frugl_codegen_c::{CSource, CgError, Options, addresses, emit_external};
use frugl_sched::{Access, Inst, Kernel, KernelBody, KernelProgram, Layout};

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

/// Emits the model for `p` with buffers placed by `layout`.
pub fn emit(p: &KernelProgram, layout: &Layout, opts: &Options) -> Result<CSource, CgError> {
    let gpu = on_gpu(p, layout);
    let mut src = emit_external(p, layout, opts, &gpu)?;
    let host = metal::host(p, &addresses(p, layout), &opts.name, &gpu);
    src.files.push(("frugl_mtl.h".into(), HOST.into()));
    src.files.push((format!("{}_metal.m", opts.name), host));
    Ok(src)
}

/// Whether each kernel of `p` runs on the GPU.
pub fn on_gpu(p: &KernelProgram, layout: &Layout) -> Vec<bool> {
    let addr = addresses(p, layout);
    p.kernels.iter().map(|k| elementwise(p, &addr, k)).collect()
}

/// True if `k` can run as one thread per element of its iteration space:
/// a parallel loop kernel with one pass that reduces and accumulates
/// nothing, has no runtime indices and stores each element at most once,
/// and where a load of memory the kernel writes reads the element its own
/// iteration writes. Inner iterations then do not depend on each other.
fn elementwise(p: &KernelProgram, addr: &[usize], k: &Kernel) -> bool {
    let KernelBody::Loop(l) = &k.body else {
        return false;
    };
    let [pass] = &l.passes[..] else { return false };
    let extents = [&l.outer[..], &pass.inner[..]].concat();
    let loads = || {
        pass.insts.iter().filter_map(|(_, i)| match i {
            Inst::Load(a) => Some(a),
            _ => None,
        })
    };
    let bytes = |a: &Access| {
        let b = p.buffer(a.buf);
        (addr[a.buf.index()], addr[a.buf.index()] + b.bytes())
    };
    // The byte address of the element, as offset and strides.
    let affine = |a: &Access| {
        let size = p.buffer(a.buf).dtype.size() as isize;
        let base = addr[a.buf.index()] as isize + a.offset * size;
        (base, a.strides.iter().map(|s| s * size).collect::<Vec<_>>())
    };
    l.parallel
        && pass.reductions.is_empty()
        && extents.iter().product::<usize>() <= u32::MAX as usize
        && loads().all(|a| a.index.is_none())
        && pass.stores.iter().all(|s| {
            let (lo, hi) = bytes(&s.access);
            !s.accumulate
                && s.access.index.is_none()
                && one_to_one(&s.access.strides, &extents)
                && loads().all(|a| {
                    let (alo, ahi) = bytes(a);
                    ahi <= lo || hi <= alo || affine(a) == affine(&s.access)
                })
        })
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
