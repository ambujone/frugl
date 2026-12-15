//! GPU backend: runs the kernels of a [`KernelProgram`] that the GPU
//! supports with Metal, and the others with the C backend.
//!
//! The output is the C backend's files with those kernels left out, plus a
//! generated Objective-C host, `<name>_metal.m`, and the fixed header
//! `frugl_mtl.h`. The host embeds the kernels as Metal source, compiles
//! them when the first step runs and dispatches them on the caller's arena
//! without copying it. So the model has the C backend's API and arena
//! layout. Its params start with the same bits. Build all `.c` and `.m`
//! files with `cc`, [`COMPILE_FLAGS`] and [`LINK_FLAGS`].
//!
//! Loop kernels run on the GPU in one of four ways. A parallel kernel
//! whose passes store each element at most once, never accumulate into
//! memory and never store through a runtime index that differs between
//! iterations runs one thread per element if it has one pass and no
//! reductions, or if no pass has inner loops or reductions, as after
//! consecutive such kernels over the same loops are merged into one (see
//! `merge.rs`). Otherwise it runs a fixed
//! number of threads per outer iteration, which split the inner iterations
//! of each pass and combine their reductions in a fixed order. Any other
//! parallel kernel runs one thread per outer iteration, which runs the
//! passes in order as C does. A kernel whose outer iterations may depend on
//! each other runs on one thread. Programs for the GPU should be scheduled
//! for [`frugl_sched::Target::Gpu`], so that few kernels need one thread.
//! A GEMM runs as 64x64 tiles of C, one threadgroup per tile, with the
//! GPU's 8x8 matrix multiply units on tiles of A and B staged in
//! threadgroup memory. Each element of C sums its products in a fixed order,
//! so runs give the same bits. On macOS 26 or later, the tiles of a GEMM
//! that reads q8 or q4 weights transposed, as reading a prompt does,
//! multiply with `matmul2d` of Metal Performance Primitives instead, which
//! is faster and gave the same bits on an M4 (see `tensor_tile` in
//! `metal.rs`). A GEMM whose C has at most 8 rows, as each
//! matmul of a model that decodes one token at a time, runs as that many
//! matrix-vector products instead: neighbouring threads load neighbouring
//! elements of B, four at a time, split k, and add their sums in a fixed
//! order. Any other GEMM with too few tiles to keep the GPU busy, or every
//! GEMM with [`GemmKernel::Reference`], runs one thread per element of C,
//! which adds the products in order of k as the portable C GEMM does. With [`GemmKernel::Mps`], Metal Performance Shaders
//! (MPS) multiplies the matrices where they lie in the arena instead. It
//! adds the products in its own order, so its results are within rounding
//! of the other kernels', not the same bits. The reference kernel stops at
//! the limits of a GEMM (see [`frugl_sched::Gemm`]), and so does the GEMV
//! at the limit on the columns of C of a transposed B and on k of B as
//! stored, which are those of attention over a KV cache. The tiled kernel
//! stops at the tile or the step of k that holds a limit, and a row kernel
//! at the limit of a pass, as the softmax of that attention has it. MPS
//! computes all of C. That gives the same results unless a cache slot past
//! the limit holds a NaN or infinity, which only a model that already made
//! one can write there. An attention whose GEMMs would not run as the GEMV
//! or the reference kernel, as reading a prompt runs it, runs as one kernel
//! instead of the GEMMs of its scores, its softmax and the GEMM of its
//! values (see [`frugl_sched::Attention`] and `attention.rs`). Each
//! threadgroup takes 8 rows of queries through the keys in blocks of 64,
//! once for the max and the sum of the softmax and once for the
//! probabilities times the values. It skips the blocks that the mask hides
//! from all its rows and stops at the limit. The probabilities round as the
//! softmax rounds them, but the products add in another order, so the
//! results are within rounding of the separate kernels'. Kernels too large
//! to index with 32 bits run as their C function between GPU command
//! buffers. When all kernels run on the GPU, a step is one command buffer,
//! or a few in a row with MPS GEMMs. A kernel waits for the kernels before
//! it only if it touches memory that one of them writes, or writes memory
//! that one of them reads, so independent kernels, such as the updates of
//! different params, run at the same time. Kernels are put in an order that
//! keeps independent kernels together (see `order.rs`). Small kernels that
//! wait for each other, such as those of a norm, run as one kernel of one
//! threadgroup (see `group.rs`). An MPS GEMM runs after every kernel before
//! it and before every kernel after it.

mod attention;
mod group;
mod merge;
mod metal;
mod order;

use frugl_codegen_c::{CSource, CgError, Options, addresses, emit_external};
use frugl_ir::DType;
use frugl_sched::{Access, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout, LoopNest, Pass};

/// The fixed host header included by every generated `<name>_metal.m`.
pub const HOST: &str = include_str!("frugl_mtl.h");

/// Compiler flags for the generated files, besides the C backend's.
pub const COMPILE_FLAGS: &[&str] = &["-fobjc-arc"];

/// Linker flags for the generated files, besides the C backend's.
pub const LINK_FLAGS: &[&str] = &[
    "-framework",
    "Metal",
    "-framework",
    "Foundation",
    "-framework",
    "MetalPerformanceShaders",
];

/// Threads per threadgroup of every kernel, `FRUGL_MTL_GROUP` in the host.
const GROUP: usize = 256;

/// Threads per simdgroup. The host fails if a device runs another width.
const SIMD: usize = 32;

/// Which kernel runs the GEMMs.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum GemmKernel {
    /// Tiles on the matrix multiply units, for GEMMs with enough tiles,
    /// matrix-vector products for C of a few rows, and the reference
    /// kernel for the others.
    #[default]
    Tiled,
    /// One thread per element of C, adding the products in order of k.
    Reference,
    /// Metal Performance Shaders' matrix multiplication. Results are within
    /// rounding of the other kernels', not the same bits.
    Mps,
}

/// Emits the model for `p` with buffers placed by `layout`, with the
/// tiled GEMM.
pub fn emit(p: &KernelProgram, layout: &Layout, opts: &Options) -> Result<CSource, CgError> {
    emit_with(p, layout, opts, GemmKernel::Tiled)
}

/// Emits the model for `p` with buffers placed by `layout` and GEMMs run
/// by `gemm`.
pub fn emit_with(
    p: &KernelProgram,
    layout: &Layout,
    opts: &Options,
    gemm: GemmKernel,
) -> Result<CSource, CgError> {
    let addr = addresses(p, layout);
    let gpu: Vec<bool> = launches(p, &addr, gemm)
        .iter()
        .map(Option::is_some)
        .collect();
    let p = &merge::merge(&order::order(p, &addr, &gpu), &addr);
    let p = &group::group(p, &addr);
    let (p, fused) = attention::fuse(p, &addr, &launches(p, &addr, gemm), gemm);
    let p = &p;
    let launches: Vec<Option<Launch>> = (launches(p, &addr, gemm).into_iter().zip(&fused))
        .map(|(l, f)| f.as_ref().map_or(l, |_| Some(Launch::Attention)))
        .collect();
    let gpu: Vec<bool> = launches.iter().map(Option::is_some).collect();
    let mut src = emit_external(p, layout, opts, &gpu)?;
    let host = metal::host(p, &addr, &opts.name, &launches, &fused);
    src.files.push(("frugl_mtl.h".into(), HOST.into()));
    src.files.push((format!("{}_metal.m", opts.name), host));
    Ok(src)
}

/// Where a kernel runs.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Place {
    /// On the GPU, with many threads.
    Gpu,
    /// On the GPU, on one thread.
    Serial,
    /// As a C function, between GPU command buffers.
    C,
}

/// Where each kernel of `p` runs.
pub fn placement(p: &KernelProgram, layout: &Layout) -> Vec<Place> {
    launches(p, &addresses(p, layout), GemmKernel::Tiled)
        .iter()
        .map(|l| match l {
            Some(Launch::Serial) => Place::Serial,
            Some(_) => Place::Gpu,
            None => Place::C,
        })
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
    /// One thread per outer iteration, which runs its passes in order.
    Threads,
    /// One thread runs the whole kernel.
    Serial,
    /// One thread per element of the GEMM's C.
    Gemm,
    /// The GEMM's few rows of C as matrix-vector products, with the threads
    /// of a column of C splitting k (see [`metal::gemv_groups`]).
    Gemv,
    /// One threadgroup per [`metal::TILE`] by `TILE` tile of the GEMM's C.
    TiledGemm,
    /// The GEMM runs in Metal Performance Shaders, outside the kernels'
    /// compute encoder.
    MpsGemm,
    /// The GEMM of an attention's values with its scores and softmax, one
    /// threadgroup per [`attention::ROWS`] rows (see `attention.rs`).
    Attention,
}

impl Launch {
    /// Threadgroups to dispatch for `body`.
    fn groups(self, body: &KernelBody) -> usize {
        let threads = match body {
            KernelBody::Gemm(g) if self == Launch::TiledGemm => {
                let t = metal::TILE;
                return g.batch * g.m.div_ceil(t) * g.n.div_ceil(t);
            }
            KernelBody::Gemm(_) if self == Launch::MpsGemm => return 0,
            KernelBody::Gemm(g) if self == Launch::Attention => {
                return g.batch * g.m / attention::ROWS;
            }
            KernelBody::Gemm(g) if self == Launch::Gemv => return metal::gemv_groups(g),
            KernelBody::Gemm(g) => g.batch * g.m * g.n,
            KernelBody::Loop(l) => {
                let rows: usize = l.outer.iter().product();
                match self {
                    Launch::Elementwise => rows * inner(l, 0),
                    Launch::Rows { threads } => rows * threads,
                    Launch::Threads => rows,
                    Launch::Serial
                    | Launch::Gemm
                    | Launch::Gemv
                    | Launch::TiledGemm
                    | Launch::MpsGemm
                    | Launch::Attention => 1,
                }
            }
        };
        threads.div_ceil(GROUP).max(1)
    }
}

fn launches(p: &KernelProgram, addr: &[u64], gemm: GemmKernel) -> Vec<Option<Launch>> {
    p.kernels.iter().map(|k| launch(p, addr, k, gemm)).collect()
}

/// Iterations of pass `i` of `l` per outer iteration.
fn inner(l: &LoopNest, i: usize) -> usize {
    l.passes[i].inner.iter().product()
}

/// How `k` runs on the GPU, or `None` if it runs in C.
///
/// Threads may split outer iterations if they are independent, which a
/// parallel kernel promises and a kernel with one outer iteration is.
/// They may split the inner iterations of a pass only if each store of the
/// pass reaches a different element on every iteration, without a runtime
/// index or accumulation, and a load of memory that the same pass stores
/// reads the element its own iteration writes. Threads of an outer
/// iteration wait for each other between passes, so a pass may read
/// anything earlier passes stored. A runtime index is checked, but a load
/// through one must not read memory the kernel stores.
fn launch(p: &KernelProgram, addr: &[u64], k: &Kernel, gemm: GemmKernel) -> Option<Launch> {
    let max = u32::MAX as usize;
    let l = match &k.body {
        KernelBody::Loop(l) => l,
        KernelBody::Gemm(g @ Gemm { batch, m, n, .. }) => {
            // A GEMM that picks its B from a table has no kernel yet.
            if batch.checked_mul(*m)?.checked_mul(*n)? > max || g.pick.is_some() {
                return None;
            }
            // MPS multiplies f32 matrices only, so a bf16 B runs in a
            // kernel of frugl's own.
            if gemm == GemmKernel::Mps && g.b.dtype == DType::F32 {
                return Some(Launch::MpsGemm);
            }
            // One thread per element of C would walk a row of B alone,
            // and its neighbours' loads would be far apart.
            if gemm != GemmKernel::Reference
                && *m <= metal::GEMV_ROWS
                && batch.checked_mul(*n)?.checked_mul(SIMD)? <= max
            {
                return Some(Launch::Gemv);
            }
            // With few tiles, few of the GPU's cores would work and one
            // thread per element is faster, unless B is quantized: a
            // thread per element decodes every weight alone, and a tile
            // decodes the weights of its columns once for all its rows.
            let t = metal::TILE;
            let tiles = batch * m.div_ceil(t) * n.div_ceil(t);
            let enough = tiles >= 8 || g.b.dtype.is_quantized();
            let tiled = gemm != GemmKernel::Reference && *m >= 16 && *n >= 16 && enough;
            return Some(if tiled {
                Launch::TiledGemm
            } else {
                Launch::Gemm
            });
        }
    };
    let bytes = |a: &Access| {
        let b = p.buffer(a.buf);
        (addr[a.buf.index()], addr[a.buf.index()] + b.bytes())
    };
    let overlap = |a: &Access, b: &Access| {
        let ((lo, hi), (blo, bhi)) = (bytes(a), bytes(b));
        lo < bhi && blo < hi
    };
    let stores: Vec<(usize, &Access)> = l
        .passes
        .iter()
        .enumerate()
        .flat_map(|(i, pass)| pass.stores.iter().map(move |s| (i, &s.access)))
        .collect();
    let rows: usize = l.outer.iter().product();
    // A store at a runtime index that is the same on every iteration, as
    // the write of a KV cache's slot is, reaches different elements on
    // different iterations if its strides do.
    let uniform = |pass: &Pass, a: &Access| {
        a.index.as_ref().is_none_or(|ix| {
            pass.insts.iter().any(|(r, i)| match i {
                Inst::Load(b) => {
                    *r == ix.reg && b.index.is_none() && b.strides.iter().all(|&s| s == 0)
                }
                _ => false,
            })
        })
    };
    let ok = (l.parallel || rows == 1)
        && l.passes.iter().enumerate().all(|(i, pass)| {
            let extents = [&l.outer[..], &pass.inner[..]].concat();
            pass.stores.iter().all(|s| {
                !s.accumulate && uniform(pass, &s.access) && one_to_one(&s.access.strides, &extents)
            }) && pass.insts.iter().all(|(_, inst)| {
                let Inst::Load(a) = inst else { return true };
                stores.iter().all(|&(j, s)| {
                    !overlap(a, s)
                        || a.index.is_none()
                            && s.index.is_none()
                            && (j != i || affine(p, addr, a) == affine(p, addr, s))
                })
            })
        });
    if !ok {
        return match (l.parallel && rows > 1, rows <= max) {
            (true, true) => Some(Launch::Threads),
            (true, false) => None,
            (false, _) => Some(Launch::Serial),
        };
    }
    let widest = (0..l.passes.len()).map(|i| inner(l, i)).max().unwrap_or(1);
    let reduces = l.passes.iter().any(|pass| !pass.reductions.is_empty());
    if let [_] = &l.passes[..]
        && !reduces
    {
        return (rows.checked_mul(widest)? <= max).then_some(Launch::Elementwise);
    }
    // Passes without inner loops, such as those of merged elementwise
    // kernels, would leave all but one thread of a row idle.
    if widest == 1 && !reduces {
        return (rows <= max).then_some(Launch::Threads);
    }
    let threads = widest.next_power_of_two().clamp(SIMD, GROUP);
    (widest <= max && rows.checked_mul(GROUP)? <= max).then_some(Launch::Rows { threads })
}

/// The byte address in the arena of the element `a` reaches, as an offset
/// and a stride per loop index.
fn affine(p: &KernelProgram, addr: &[u64], a: &Access) -> (isize, Vec<isize>) {
    let size = p.buffer(a.buf).dtype.size() as isize;
    let base = addr[a.buf.index()] as isize + a.offset * size;
    (base, a.strides.iter().map(|s| s * size).collect())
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
