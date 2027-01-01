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
//! Loop kernels run on the GPU in one of seven ways. A parallel kernel
//! whose passes store each element at most once, never accumulate into
//! memory and never store through a runtime index that differs between
//! iterations runs one thread per element if it has one pass and no
//! reductions, or if no pass has inner loops or reductions, as after
//! consecutive such kernels over the same loops are merged into one (see
//! `merge.rs`). Otherwise it runs a fixed
//! number of threads per outer iteration, which split the inner iterations
//! of each pass and combine their reductions in a fixed order. If the outer
//! iterations are the columns of a matrix that it sums over the rows, the 32
//! threads of a simdgroup take neighbouring columns and add in that same
//! order. Any other
//! parallel kernel runs one thread per outer iteration, which runs the
//! passes in order as C does. A scan runs one thread per iteration of the
//! loops outside its ordered ones, which keeps the state in memory of its
//! own. A scatter_add into the rows of a table, as the gradient of token
//! embeddings is, runs 32 threads per column, each with every 32nd row of
//! the table. A kernel whose outer iterations may depend on
//! each other runs on one thread. Programs for the GPU should be scheduled
//! for [`frugl_sched::Target::Gpu`] or [`frugl_sched::Target::Metal`], so
//! that few kernels need one thread.
//! Attention with a mask of its own, scheduled for
//! [`frugl_sched::Target::Metal`], runs as one kernel forward and two
//! backward that store no scores (see `masked.rs`). A forward pass alone,
//! as of a validation loss, has the first. A shape that those kernels
//! refuse runs as C.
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
//! one can write there. Kernels too large to index
//! with 32 bits run as their C function between GPU command buffers. When
//! all kernels run on the GPU, a step is one command buffer, or a few in a
//! row with MPS GEMMs. A kernel waits for the kernels before it only if it
//! touches memory that one of them writes, or writes memory that one of
//! them reads, so independent kernels, such as the updates of different
//! params, run at the same time. Kernels are put in an order that keeps
//! independent kernels together (see `order.rs`). The kernels of a norm run
//! as the passes of one kernel with a threadgroup per row (see
//! [`frugl_sched::rows`]). Small kernels that wait for each other, such as
//! those of a model that decodes one token at a time, run as one kernel of
//! one threadgroup (see `group.rs`). An MPS GEMM runs after every kernel
//! before it and before every kernel after it.

mod group;
mod masked;
mod merge;
mod metal;
mod order;

use frugl_codegen_c::{CSource, CgError, Options, addresses, emit_external};
use frugl_ir::{DType, ReduceOp};
use frugl_sched::{
    Access, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout, LoopNest, Part, Pass, Reduction,
    Reg, SIDE, Store,
};
use std::sync::Arc;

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
    if p.buffers.iter().any(|b| b.dtype == DType::Ternary) {
        return Err(CgError(
            "Metal has no kernels for ternary weights. Use `--weights q4`".into(),
        ));
    }
    let addr = addresses(p, layout);
    let (p, launches) = arrange(p, &addr, gemm);
    let gpu: Vec<bool> = launches.iter().map(Option::is_some).collect();
    let mut src = emit_external(&p, layout, opts, &gpu)?;
    let host = metal::host(&p, &addr, &opts.name, &launches);
    src.files.push(("frugl_mtl.h".into(), HOST.into()));
    src.files.push((format!("{}_metal.m", opts.name), host));
    Ok(src)
}

/// The kernels of `p` as a step dispatches them, joined and in order, and how
/// each runs.
fn arrange(
    p: &KernelProgram,
    addr: &[u64],
    gemm: GemmKernel,
) -> (KernelProgram, Vec<Option<Launch>>) {
    let on_gpu = |p: &KernelProgram| -> Vec<bool> {
        let launches = launches(p, addr, gemm);
        launches.iter().map(Option::is_some).collect()
    };
    // The scheduler puts the kernels of an update or a norm next to each
    // other. They are joined before the order by dependency moves the
    // kernels of others in between.
    let p = &merge::rows(&merge::merge(p, addr), addr);
    let p = &merge::merge(&order::order(p, addr, &on_gpu(p)), addr);
    let p = group::group(p, addr);
    let launches = launches(&p, addr, gemm);
    (p, launches)
}

/// The kernels that a step dispatches for `p`: those of `p` joined and in
/// order.
pub fn joined_kernels(p: &KernelProgram, layout: &Layout) -> KernelProgram {
    arrange(p, &addresses(p, layout), GemmKernel::Tiled).0
}

/// What each kernel that [`emit_with`] writes for `p` computes and how it
/// runs, for a table of their times. A GEMM is `batch x m x k x n`.
pub fn describe(p: &KernelProgram, layout: &Layout, gemm: GemmKernel) -> Vec<String> {
    let (p, launches) = arrange(p, &addresses(p, layout), gemm);
    let line = |(k, launch): (&Arc<Kernel>, &Option<Launch>)| {
        let way = launch.map_or("C".into(), |l| format!("{l:?}"));
        match &k.body {
            KernelBody::Gemm(g) => {
                let t = |t| if t { "^T" } else { "" };
                let size = [g.batch, g.m, g.k, g.n].map(|n| n.to_string()).join("x");
                format!("{way} {size}, A{} B{} {}", t(g.ta), t(g.tb), g.b.dtype)
            }
            KernelBody::Loop(l) => {
                let passes: Vec<_> = l.passes.iter().map(|pass| &pass.inner).collect();
                format!("{way} {:?} {passes:?} {}", l.outer, k.label)
            }
            KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => {
                format!("{way} {}", k.label)
            }
        }
    };
    p.kernels.iter().zip(&launches).map(line).collect()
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
    /// As [`Launch::Rows`] for sums over rows whose outer iterations are
    /// columns, as those of a bias gradient: the 32 threads of a simdgroup
    /// take neighbouring columns, so that their loads lie side by side, and
    /// each runs the iterations of 32 threads of its column. They add in the
    /// same order.
    Columns { threads: usize },
    /// One thread per outer iteration, which runs its passes in order.
    Threads,
    /// [`SIMD`] threads per outer iteration of a scatter_add, each with its
    /// share of the rows that the sums go to.
    Scatter,
    /// One thread per iteration of the outer loops before the ordered ones
    /// of a scan. It runs the ordered loops and keeps the state of the scan
    /// in memory of its own.
    Scan,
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
    /// One threadgroup per tile of [`SIDE`] queries, or of keys for the
    /// gradients of the keys and the values, of a [`Masked`] attention.
    Masked,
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
            KernelBody::Gemm(g) if self == Launch::Gemv => return metal::gemv_groups(g),
            KernelBody::Gemm(g) => g.batch * g.m * g.n,
            KernelBody::Conv(_) => unreachable!("the scheduler refuses a convolution on Metal"),
            KernelBody::Fetch(_) | KernelBody::Attention(_) => {
                unreachable!("only a step for CUDA has these")
            }
            KernelBody::Masked(a) => {
                let rows = match a.part {
                    Part::Keys => a.keys,
                    _ => a.m,
                };
                return a.batch * rows / SIDE;
            }
            KernelBody::Loop(l) => {
                let rows: usize = l.outer.iter().product();
                match self {
                    Launch::Elementwise => rows * inner(l, 0),
                    Launch::Rows { threads } => rows * threads,
                    Launch::Columns { threads } => rows.div_ceil(SIMD) * threads,
                    Launch::Scatter => rows.next_multiple_of(SIMD) * SIMD,
                    Launch::Threads => rows,
                    Launch::Scan => l.outer[..l.outer.len() - l.ordered].iter().product(),
                    Launch::Serial
                    | Launch::Gemm
                    | Launch::Gemv
                    | Launch::TiledGemm
                    | Launch::MpsGemm
                    | Launch::Masked => 1,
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
fn launch(p: &KernelProgram, addr: &[u64], k: &Kernel, gemm: GemmKernel) -> Option<Launch> {
    let max = u32::MAX as usize;
    let l = match &k.body {
        // A scan that one thread would run is faster in C.
        KernelBody::Loop(l) if l.ordered > 0 => {
            let threads: usize = l.outer[..l.outer.len() - l.ordered].iter().product();
            return (l.parallel && threads <= max).then_some(Launch::Scan);
        }
        KernelBody::Loop(l) => l,
        KernelBody::Conv(_) | KernelBody::Fetch(_) | KernelBody::Attention(_) => return None,
        KernelBody::Masked(a) => {
            return masked::fits(a).then_some(Launch::Masked);
        }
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
    let rows: usize = l.outer.iter().product();
    if !p.splits(addr, l, true) {
        return match (l.parallel && rows > 1, rows <= max) {
            (true, true) if rows.checked_mul(2 * SIMD)? <= max && scatters(p, addr, l) => {
                Some(Launch::Scatter)
            }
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
    let launch = match columns(l) {
        true => Launch::Columns { threads },
        false => Launch::Rows { threads },
    };
    (widest <= max && rows.checked_mul(GROUP)? <= max).then_some(launch)
}

/// Whether `l` is a scatter_add that adds rows to rows of its result at an
/// index that is the same for all outer iterations, such as the gradient of
/// a token table. One thread for each column would add them one after
/// another and wait for memory each time. The last pass only adds to the
/// result and loads nothing from it. One before it stores what each row
/// starts from.
fn scatters(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> bool {
    let outer = l.outer.len();
    let Some((add, first)) = l.passes.split_last() else {
        return false;
    };
    let [
        Store {
            access,
            accumulate: true,
            ..
        },
    ] = &add.stores[..]
    else {
        return false;
    };
    let Some(ix) = &access.index else {
        return false;
    };
    let loads: Vec<(Reg, &Access)> = (add.insts.iter())
        .filter_map(|(r, i)| match i {
            Inst::Load(a) => Some((*r, a)),
            _ => None,
        })
        .collect();
    let starts = |pass: &Pass| {
        let row = |a: &Access| a.index.is_none() && a.strides.last() == Some(&ix.stride);
        pass.inner == [ix.bound]
            && pass.reductions.is_empty()
            && pass.stores.iter().all(|s| row(&s.access))
    };
    add.reductions.is_empty()
        && p.buffer(access.buf).dtype == DType::F32
        && access.strides[outer..].iter().all(|&s| s == 0)
        && loads
            .iter()
            .all(|(_, a)| a.index.is_none() && !p.overlap(addr, a, access))
        && (loads.iter()).any(|(r, a)| *r == ix.reg && a.strides[..outer].iter().all(|&s| s == 0))
        && first.iter().all(starts)
}

/// Whether the outer iterations of row kernel `l` are columns that it sums
/// over the rows of a matrix: each pass either only adds up values that lie
/// next to those of the next column, or has no inner loops.
fn columns(l: &LoopNest) -> bool {
    let Some(&cols) = l.outer.last() else {
        return false;
    };
    let last = l.outer.len() - 1;
    let sums = |pass: &Pass| {
        let plain = |r: &Reduction| r.op == ReduceOp::Sum && !r.wide;
        let next = |a: &Access| a.strides[last] == 1 && a.strides.last().is_some_and(|&s| s != 1);
        pass.stores.is_empty()
            && pass.limit.is_none()
            && pass.reductions.iter().all(plain)
            && pass.accesses().any(next)
            && pass.accesses().all(|a| a.index.is_none())
    };
    let one = |pass: &Pass| pass.reductions.is_empty() && pass.inner.iter().all(|&n| n == 1);
    cols >= SIMD
        && l.passes
            .iter()
            .all(|pass| one(pass) || !pass.reductions.is_empty() && sums(pass))
}
