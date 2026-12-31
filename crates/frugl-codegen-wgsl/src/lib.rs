//! WebGPU backend: the kernels of a [`KernelProgram`] scheduled for
//! [`frugl_sched::Target::Gpu`] as WGSL, for a page that trains on the
//! graphics chip of the visitor.
//!
//! WGSL has no pointers and may not bind one buffer twice if a kernel writes
//! to it. So the whole arena is one array of 32-bit words, and a kernel
//! reads where each of its buffers starts from a small table. Kernels that
//! differ only in that share their text and one pipeline, as on Metal. An
//! f32 is the bits of a word. A GEMM whose sizes are multiples of 4 sees
//! the same memory as an array of vectors. Several elements of a narrow type
//! share a word. A kernel that stores such a type changes its bits of a word
//! with atomics, since another invocation may store the others.
//!
//! A kernel runs in one of six ways. A loop kernel whose iterations are
//! independent runs one invocation per iteration, or if it sums over rows
//! one workgroup per row, whose invocations split each pass and add their
//! sums in a fixed order. A scatter_add into the rows of a table runs
//! [`GROUP`] invocations per column that share the rows. A scan runs one
//! invocation per column, which takes the rows in order. Any other parallel
//! kernel runs one invocation per outer iteration and the rest run on one. In
//! a GEMM each invocation computes a 4x4 block of C. Nothing here needs an
//! extension of WebGPU, such as subgroups or 16-bit floats.

mod gemm;
pub mod spirv;
mod text;

use frugl_codegen_c::{addresses, arena_bytes};
use frugl_ir::{DType, QBLOCK};
use frugl_sched::{
    BufferId, Cache, Inst, Keep, Kernel, KernelBody, KernelProgram, Layout, LoopNest, Pass,
    RowLaunch, Rows, Way,
};
use std::collections::HashMap;

/// Invocations per workgroup. Every device with WebGPU has at least 128.
const GROUP: usize = 64;

/// A step for a page: what it has to compile, and what to run in order.
pub struct Wgsl {
    /// The WGSL of each pipeline. The entry point is `main`.
    pub pipelines: Vec<String>,
    pub kernels: Vec<Dispatch>,
    /// What comes from the disk before which kernel, in order.
    pub reads: Vec<Read>,
    /// The experts of which the arena holds those used last, if any wait.
    pub cache: Cache,
    /// What brings experts there, with the kernel before which it runs.
    pub keeps: Vec<(usize, Keep)>,
    /// Bytes of the arena.
    pub bytes: u64,
    /// The byte address of each buffer of the program in the arena.
    pub addr: Vec<u64>,
}

/// Bytes of a frozen weight on the disk that go into the arena.
pub struct Read {
    /// The kernel before which they are there.
    pub before: usize,
    /// The place of the first one in the arena and in the weights, which start
    /// at 0 on the disk.
    pub to: u64,
    pub from: u64,
    /// How many, or those of a row if there are `rows`.
    pub bytes: u64,
    /// What picks the rows that come, one after another.
    pub rows: Option<Rows>,
}

/// One kernel of a step.
pub struct Dispatch {
    /// Its index in [`Wgsl::pipelines`].
    pub pipeline: usize,
    pub workgroups: usize,
    /// About how many numbers the card could compute meanwhile.
    pub work: u64,
    /// The turns of its loops that one invocation takes, one after another.
    pub turns: u64,
    /// Where each of its buffers starts, in elements, or for a GEMM on
    /// vectors in vectors.
    pub at: Vec<u64>,
}

/// How the iterations of a loop kernel map to invocations.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Launch {
    /// One per iteration of its only pass.
    Each,
    /// A workgroup per outer iteration.
    Rows,
    /// A workgroup per outer iteration of a scatter_add. Invocation `j` adds
    /// the rows that are `j` modulo [`GROUP`].
    Scatter,
    /// One per outer iteration.
    Threads,
    /// One per iteration of the outer loops before the ordered ones.
    Scan,
    /// One for the whole kernel.
    Serial,
}

impl Launch {
    fn workgroups(self, l: &LoopNest) -> usize {
        let rows: usize = l.outer.iter().product();
        match self {
            Launch::Each => (rows * inner(&l.passes[0])).div_ceil(GROUP),
            Launch::Rows | Launch::Scatter => rows,
            Launch::Threads => rows.div_ceil(GROUP),
            Launch::Scan => {
                let steps: usize = l.outer[l.outer.len() - l.ordered..].iter().product();
                (rows / steps.max(1)).div_ceil(GROUP)
            }
            Launch::Serial => 1,
        }
    }

    /// About how many numbers the card could compute while it runs `l`.
    fn work(self, l: &LoopNest) -> usize {
        match self {
            // Each invocation of a group reads all indices.
            Launch::Scatter => l.work() * GROUP,
            // All but one invocation wait.
            Launch::Serial => l.work() * GROUP * GROUP,
            _ => l.work(),
        }
    }

    /// The turns of the loops of `l` that one invocation takes.
    fn turns(self, l: &LoopNest) -> usize {
        let passes = || l.passes.iter().map(inner);
        let rows = l.outer.iter().product::<usize>();
        match self {
            Launch::Each => 1,
            Launch::Rows => passes().map(|n| n.div_ceil(GROUP)).sum(),
            Launch::Threads | Launch::Scatter => passes().sum(),
            Launch::Scan => {
                let steps = l.outer[l.outer.len() - l.ordered..]
                    .iter()
                    .product::<usize>();
                steps * passes().sum::<usize>()
            }
            Launch::Serial => rows * passes().sum::<usize>(),
        }
    }
}

/// Iterations of `pass` per outer iteration.
fn inner(pass: &Pass) -> usize {
    pass.inner.iter().product()
}

fn launch(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> Launch {
    if l.ordered > 0 {
        return match l.parallel {
            true => Launch::Scan,
            false => Launch::Serial,
        };
    }
    if !p.splits(addr, l, false) {
        return match l.parallel {
            true if scatters(p, addr, l) => Launch::Scatter,
            true => Launch::Threads,
            false => Launch::Serial,
        };
    }
    let reduces = l.passes.iter().any(|pass| !pass.reductions.is_empty());
    match &l.passes[..] {
        _ if reduces => Launch::Rows,
        [_] => Launch::Each,
        _ if l.passes.iter().all(|pass| inner(pass) == 1) => Launch::Threads,
        _ => Launch::Rows,
    }
}

/// Whether the last pass of `l` only adds rows to rows of its result at an
/// index that is the same for all outer iterations, as the gradient of a
/// table of tokens does, and any pass before it stores what these start from.
fn scatters(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> bool {
    let outer = l.outer.len();
    let Some((add, first)) = l.passes.split_last() else {
        return false;
    };
    let [store] = &add.stores[..] else {
        return false;
    };
    let Some(ix) = store.access.index.as_ref().filter(|_| store.accumulate) else {
        return false;
    };
    let loads = || {
        add.insts.iter().filter_map(|(r, i)| match i {
            Inst::Load(a) => Some((*r, a)),
            _ => None,
        })
    };
    add.reductions.is_empty()
        && store.access.strides[outer..].iter().all(|&s| s == 0)
        && loads().all(|(_, a)| a.index.is_none() && !p.overlap(addr, a, &store.access))
        && loads().any(|(r, a)| r == ix.reg && a.strides[..outer].iter().all(|&s| s == 0))
        && first.iter().all(|pass| {
            pass.inner == [ix.bound]
                && pass.reductions.is_empty()
                && pass.insts.iter().all(|(_, i)| !matches!(i, Inst::Load(_)))
                && (pass.stores.iter()).all(|s| {
                    s.access.index.is_none() && s.access.strides.last() == Some(&ix.stride)
                })
        })
}

/// `p` with kernels joined as on Metal, since a browser takes tens of
/// microseconds to start one.
fn joined(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let how = |k: &Kernel| match &k.body {
        KernelBody::Loop(l) => Some(launch(p, addr, l)),
        _ => None,
    };
    let merge = |p: &KernelProgram| frugl_sched::merge(p, addr, |k| how(k) == Some(Launch::Each));
    merge(&frugl_sched::rows(&merge(p), addr, |k| match how(k) {
        Some(Launch::Rows) => RowLaunch::Rows { threads: GROUP },
        Some(Launch::Each) => RowLaunch::Elementwise,
        _ => RowLaunch::Other,
    }))
}

/// Emits the WGSL of `p`, with buffers placed by `layout`.
pub fn emit(p: &KernelProgram, layout: &Layout) -> Wgsl {
    let mut addr = addresses(p, layout);
    let host = arena_bytes(p, layout) - layout.host_bytes;
    let mut p = joined(p, &addr);
    let cache = frugl_sched::through_cache(&mut p, &mut addr);
    let mut reads = Vec::new();
    let mut keeps = Vec::new();
    let mut pipelines: Vec<String> = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut kernels = Vec::new();
    for (i, k) in p.kernels.iter().enumerate() {
        if let Some(keep) = cache.keep(i) {
            keeps.push((kernels.len(), keep.clone()));
        }
        let ((text, at, workgroups), work, turns) = match &k.body {
            KernelBody::Loop(l) => {
                let launch = launch(&p, &addr, l);
                let (text, at) = text::kernel(&p, &addr, l, launch);
                let work = (launch.work(l), launch.turns(l));
                ((text, at, launch.workgroups(l)), work.0, work.1)
            }
            KernelBody::Gemm(g) => (gemm::kernel(&p, &addr, g), g.work(), g.k.div_ceil(4)),
            KernelBody::Conv(_) => unreachable!("only the CPU target has them"),
            KernelBody::Fetch(f) => {
                assert!(f.way == Way::ToGpu, "a page copies nothing back");
                let at = |b: BufferId| addr[b.index()];
                let (from, to) = (p.buffer(f.from), p.buffer(f.to));
                // The elements that lie one after another.
                let n = f.rows.map_or(to.elems, |r| from.elems / r.bound);
                let mut read = |bytes: u64, from_at: u64, to_at: u64| {
                    reads.push(Read {
                        before: kernels.len(),
                        to: at(f.to) + to_at,
                        from: at(f.from) - host + from_at,
                        bytes,
                        rows: f.rows,
                    })
                };
                let d = from.dtype;
                if d.is_quantized() {
                    // The codes and then the scales.
                    read(d.code_bytes(n), d.code_bytes(f.first), 0);
                    let start = d.code_bytes(from.elems) + d.scale_bytes(f.first);
                    read(d.scale_bytes(n), start, d.code_bytes(to.elems));
                } else {
                    read(d.bytes(n), d.bytes(f.first), 0);
                }
                continue;
            }
            KernelBody::Attention(_) | KernelBody::Masked(_) => {
                unreachable!("only a step for CUDA has these")
            }
        };
        let pipeline = *seen.entry(text).or_insert_with_key(|text| {
            pipelines.push(text.clone());
            pipelines.len() - 1
        });
        kernels.push(Dispatch {
            pipeline,
            workgroups,
            work: work as u64,
            turns: turns as u64,
            at,
        });
    }
    Wgsl {
        pipelines,
        kernels,
        reads,
        // The weights on the disk come last. The cache is in their place.
        bytes: host + cache.bytes,
        cache,
        keeps,
        addr,
    }
}

/// What each kernel of [`emit`] does, in words for a table of their times.
pub fn describe(p: &KernelProgram, layout: &Layout) -> Vec<String> {
    let addr = addresses(p, layout);
    let p = joined(p, &addr);
    let line = |k: &std::sync::Arc<Kernel>| match &k.body {
        KernelBody::Gemm(g) => {
            let t = |t| if t { "^T" } else { "" };
            let size = [g.batch, g.m, g.k, g.n].map(|n| n.to_string()).join("x");
            let (a, b) = (g.a.dtype, g.b.dtype);
            format!("GEMM {size}, {a}{} {b}{}", t(g.ta), t(g.tb))
        }
        KernelBody::Loop(l) => {
            let passes: Vec<_> = l.passes.iter().map(|pass| &pass.inner).collect();
            format!(
                "{:?} {:?} {passes:?} {}",
                launch(&p, &addr, l),
                l.outer,
                k.label
            )
        }
        _ => k.label.clone(),
    };
    p.kernels.iter().map(line).collect()
}

/// How a kernel sees the memory.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Mem {
    /// As words.
    Words,
    /// As words of which it stores parts with `put_part`.
    Parts,
    /// As vectors of four words.
    Vectors,
}

/// The variable of the memory and what reads and writes a word of it.
fn memory(how: Mem) -> String {
    let (name, ty, read, write) = match how {
        Mem::Words => ("mem", "u32", "mem[i]", "mem[i] = v"),
        Mem::Parts => (
            "mem",
            "atomic<u32>",
            "atomicLoad(&mem[i])",
            "atomicStore(&mem[i], v)",
        ),
        Mem::Vectors => (
            "mem4",
            "vec4<u32>",
            "mem4[i / 4][i % 4]",
            "mem4[i / 4][i % 4] = v",
        ),
    };
    let mut w = format!(
        "@group(0) @binding(0) var<storage, read_write> {name}: array<{ty}>;
fn word(i: i32) -> u32 {{ return {read}; }}
fn put(i: i32, v: u32) {{ {write}; }}
"
    );
    if how == Mem::Parts {
        w += "// Sets the bits from `shift` on that `mask` counts to v.
fn put_part(i: i32, shift: u32, mask: u32, v: u32) {
  atomicAnd(&mem[i], ~(mask << shift));
  atomicOr(&mem[i], v << shift);
}
";
    }
    w
}

/// The value of element `j` of a tensor of the narrow type `d`, whose words
/// start at `words` and the words of its scales at `scales`.
fn narrow(d: DType, words: &str, scales: &str, j: &str) -> String {
    let scaled = |code: String| {
        format!(
            "f32({code}) * frugl_bf16(word({scales} + {j} / {}), {j} / {QBLOCK})",
            2 * QBLOCK
        )
    };
    match d {
        DType::Bool => format!("frugl_bool(word({words} + {j} / 4), {j})"),
        DType::I8 => format!("f32(frugl_i8(word({words} + {j} / 4), {j}))"),
        DType::BF16 => format!("frugl_bf16(word({words} + {j} / 2), {j})"),
        DType::F16 => format!("frugl_f16(word({words} + {j} / 2), {j})"),
        DType::Q8 => scaled(format!("frugl_i8(word({words} + {j} / 4), {j})")),
        // Byte k of a block has values k and k + 16.
        DType::Q4 => scaled(format!(
            "frugl_q4(word({words} + {j} / 32 * 4 + {j} % 16 / 4), {j})"
        )),
        DType::Ternary => format!(
            "f32(i32((word({words} + {j} / 16) >> u32({j} % 16 * 2)) & 3u) - 1) * \
             frugl_f16(word({scales} + {j} / {}), {j} / {})",
            2 * d.block(),
            d.block()
        ),
        DType::Fp4 => scaled(format!(
            "frugl_fp4(word({words} + {j} / 32 * 4 + {j} % 16 / 4), {j})"
        )),
        DType::F32 | DType::I32 => unreachable!("{d} fills a word"),
    }
}

/// The helpers that each pipeline starts with, for kernels of at most `slots`
/// groups of four starts.
pub fn prelude(slots: usize) -> String {
    include_str!("frugl_rt.wgsl").replace("SLOTS", &slots.to_string())
}
