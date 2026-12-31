//! CUDA backend: emits a [`KernelProgram`] placed by a [`Layout`] as one
//! `<name>.cu` file, with the C backend's `<name>.h` and `frugl_rt.h` and
//! the fixed host header `frugl_cuda.h`.
//!
//! The model has the C backend's API and arena layout. Its params start
//! with the same bits, so the code that loads a C step can load this one.
//! The kernels run on a copy of the arena in device memory. The host arena
//! holds what the caller reads and writes: `frugl_cuda.h` says what is
//! copied when. Build the file with `nvcc`, [`NVCC_FLAGS`] and
//! [`NVCC_LINK_FLAGS`], or without the CUDA toolkit with NVRTC,
//! [`NVRTC_FLAGS`] and [`host_half`].
//!
//! Loop kernels run in one of four ways, chosen as the Metal backend
//! chooses them. A parallel kernel whose passes store each element at most
//! once, never accumulate into memory and never store through a runtime
//! index runs one thread per element if it has one pass and no reductions,
//! or if no pass has inner loops or reductions, as after consecutive such
//! kernels over the same loops are merged into one (see
//! [`frugl_sched::merge`]). With inner loops and more passes or reductions
//! it runs one block per outer iteration, whose threads split the inner
//! iterations of each pass and combine their reductions in a fixed order.
//! If no pass has more than a few inner iterations, such as a sum over two
//! values, each outer iteration has one thread instead, which runs them in
//! order.
//! The scatter_add of many rows runs 32 threads per outer iteration, which
//! share the rows that the sums go to.
//! Any other parallel kernel runs one thread per outer iteration, which
//! runs the passes in order as C does, and a scan one thread per iteration
//! of the loops before its ordered ones. A kernel whose outer iterations may
//! depend on each other runs on one thread.
//! Kernels over the same rows, such as those of a norm and of its
//! gradient, then run as one kernel with a block per row (see `rows.rs`),
//! and small kernels that follow each other as one kernel of one block
//! (see `group.rs`). The passes of such a kernel that go over the same
//! elements run as one loop (see `passes.rs`).
//! Programs for this backend should be scheduled for
//! [`frugl_sched::Target::Cuda`], so that few kernels need one thread. A
//! GEMM is a cuBLAS call, unless its C has few rows: then it is a kernel
//! that reads B once at the speed of memory (see `gemv.rs`), in bf16, f16,
//! a quantized one as stored. Both stop at the filled part of a KV cache. Any
//! other GEMM whose B is a param in bf16 or quantized widens B to f32 or f16 a
//! slice at a time for cuBLAS (see [`Widen`]), and one whose B is in f16,
//! such as a KV cache, widens the filled part of it to f32. An attention
//! that reads a prompt into such a cache is one kernel instead of two or
//! three GEMMs and a softmax (see `attention.rs`).
//!
//! The kernels of a step that generates a token share a launch if they do
//! not wait for each other (see `together.rs`).
//!
//! Kernels receive the arena offsets of their buffers as arguments, so
//! kernels that differ only in where their buffers live, such as the same
//! op in each layer, share one function. A function is named by a hash of
//! its text, so the same kernel has the same name in every program and a
//! compiled one can be used again (see [`kernels`]).
//!
//! The same file compiles as plain C with [`EMULATE_FLAGS`]. Each launch
//! then runs the blocks and threads of its kernel one after another on the
//! CPU, which tests everything but the GPU's arithmetic and cuBLAS without
//! a GPU.

mod attention;
mod cache;
mod gemv;
mod group;
mod iota;
mod kernel;
mod masked;
mod passes;
mod rows;
mod together;

use frugl_codegen_c::{CSource, CgError, Options, addresses, comment_safe, emit_host};
use frugl_ir::{DType, Phase, SCALE};
use frugl_sched::{
    Access, Fetch, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout, Limit, LoopNest, Matrix,
    Pass, Rows, Store, Touch, Way,
};
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;
use together::{Part, together};

pub use frugl_sched::F16_PRODUCTS;

const NO_CONV: &str = "the scheduler writes loops for a convolution on a GPU";

/// The fixed host header included by every generated `<name>.cu`.
pub const HOST: &str = include_str!("frugl_cuda.h");

/// What [`HOST`] includes in place of the headers of the CUDA toolkit when
/// [`host_half`] compiles it.
const DRIVER: &str = include_str!("frugl_driver.h");

/// `nvcc` flags that compile a `<name>.cu` for a shared library. Without
/// fused multiply-adds the kernels round like the C backend's. `-O1` is for
/// the host code, which only launches kernels: `-O2` takes longer to
/// compile and a step no less time. Kernels always get `-O3`.
pub const NVCC_FLAGS: &[&str] = &["-O1", "-Xcompiler", "-fPIC", "--fmad=false"];

/// `nvcc` flags that link the library, after its source or object files.
pub const NVCC_LINK_FLAGS: &[&str] = &["-shared", "-lcublas"];

/// The arguments of the two `nvcc` that compile the kernels and the host
/// code of `<name>.cu` next to each other, to `<name>.fatbin` and
/// `<name>.cu.o`. With [`NVCC_FLAGS`] one `nvcc` does one after the other.
/// The library also needs [`link_kernels`]. The kernels can also come from
/// files of [`kernels_file`]. The host code of a step is one long function
/// of launches, a tiny part of the time of a step. `-O1` takes three times
/// as long to compile it.
pub fn halves(name: &str) -> [String; 2] {
    [
        format!("-fatbin -DFRUGL_CUDA_KERNELS --fmad=false {name}.cu -o {name}.fatbin"),
        format!("-x c++ -c -O0 -Xcompiler -fPIC -DFRUGL_CUDA_HOST {name}.cu -o {name}.cu.o"),
    ]
}

/// The options with which NVRTC compiles the kernels of a file of
/// [`kernels_file`] as the first of the [`halves`] does. It also needs the
/// GPU's architecture.
pub const NVRTC_FLAGS: &[&str] = &["-DFRUGL_CUDA_KERNELS", "--fmad=false"];

/// The arguments of the `cc` that compiles the host code of `<name>.cu`
/// without the CUDA toolkit, to `<name>.cu.o`. It uses nothing of the C++
/// library, so `cc` can link it. The library also needs cuBLAS.
pub fn host_half(name: &str) -> String {
    format!(
        "-x c++ -std=c++11 -c -O0 -fPIC -fno-exceptions -fno-rtti -fno-threadsafe-statics \
         -DFRUGL_CUDA_DRIVER -DFRUGL_CUDA_HOST {name}.cu -o {name}.cu.o"
    )
}

/// What starts the line of a generated kernel, before its name.
const KERNEL: &str = "FRUGL_CUDA_KERNEL void ";

/// What comes between the two for a kernel with blocks of more than
/// [`BLOCK`] threads.
const LONG: &str = "FRUGL_CUDA_LONG ";

/// The name of the kernel with the arguments and body `text`: its FNV-1a
/// hash.
fn kernel_name(text: &str) -> String {
    format!("frugl_{:016x}", hash(text))
}

fn hash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The name and the text of each generated kernel in `source`, a
/// `<name>.cu` of [`emit_with`]. Kernels with the same name are the same.
pub fn kernels(source: &str) -> impl Iterator<Item = (&str, &str)> {
    source.match_indices(KERNEL).map(|(at, _)| {
        let text = &source[at..];
        let end = text.find("\n}\n").expect("a kernel ends with a brace") + 3;
        let name = &text[KERNEL.len()..end];
        let name = &name[..name.find('(').expect("a kernel has arguments")];
        (name.strip_prefix(LONG).unwrap_or(name), &text[..end])
    })
}

/// A `.cu` file with only the kernels `texts`, and those of `frugl_cuda.h` if
/// `header` says so, for the first arguments of [`halves`]. One file of a
/// library needs the latter, which take as long to compile as many others.
pub fn kernels_file<'a>(texts: impl Iterator<Item = &'a str>, header: bool) -> String {
    let own = match header {
        true => "",
        false => "#define FRUGL_CUDA_OWN_KERNELS\n",
    };
    let mut s = format!("{own}#include \"frugl_cuda.h\"\n\n");
    s.extend(texts);
    s
}

/// A C file that puts the kernels of each `<name>.fatbin` in the library
/// and lists them for `frugl_cuda.h`.
pub fn link_kernels<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let (mut s, mut list) = (String::new(), String::new());
    for n in names {
        writeln!(
            s,
            r#"__asm__(".section .rodata\n.balign 64\n.globl {n}_kernels\n.hidden {n}_kernels\n"
        "{n}_kernels:\n.incbin \"{n}.fatbin\"\n.text\n");"#
        )
        .unwrap();
        writeln!(s, "extern const unsigned char {n}_kernels[];").unwrap();
        writeln!(list, "    {{{n}_kernels, 0}},").unwrap();
    }
    writeln!(
        s,
        "struct {{\n    const unsigned char *code;\n    void *module;\n}} frugl_cuda_pieces[] __attribute__((visibility(\"hidden\"))) = {{\n{list}    {{0, 0}},\n}};"
    )
    .unwrap();
    s
}

/// GPU memory that CUDA keeps for itself besides the memory of a model,
/// its arena and [`wide_bytes`]: the context, cuBLAS and the code of the
/// kernels. It grows with the GPU.
/// With CUDA 13.0, GPUs peaked above those two by 125 to 140 MiB on a T4,
/// 255 to 280 MiB on an A10 for LoRA of Qwen models of 9B to 30B params
/// and about 420 MiB on an L40S serving Llama 3.3 70B. A GPU larger than
/// an L40S may need more.
pub const RESERVED: u64 = 512 << 20;

/// `cc` flags that compile a `<name>.cu` as C that runs on the CPU. Add
/// the C backend's flags for its GEMM.
pub const EMULATE_FLAGS: &[&str] = &[
    "-x",
    "c",
    "-std=c99",
    // For `madvise`.
    "-D_DEFAULT_SOURCE",
    "-DFRUGL_CUDA_EMULATE",
];

/// Threads per block of kernels that run one thread per element or per
/// outer iteration, `FRUGL_CUDA_BLOCK` in the host.
const BLOCK: usize = 256;

/// Threads per block of a scan. The states of 64 threads, 128 values each
/// for Qwen3.5-0.8B, fit in the 64 KiB of L1 cache of a T4's processor, and
/// more threads would leave some of its processors without a block.
const SCAN_BLOCK: usize = 64;

/// The fewest threads of a block that splits the inner iterations of an
/// outer iteration. The most is [`BLOCK`].
const MIN_ROW: usize = 32;

/// The most inner iterations of a pass that one thread runs for its outer
/// iteration when the kernel has many. A block of [`MIN_ROW`] threads would
/// leave most of its threads idle: the 84 kernels of a LoRA step of
/// Qwen3-0.6B that add up two values per element took 62 ms on a T4 as
/// blocks and 1.3 ms with one thread per element.
const SHORT_ROW: usize = 8;

/// The threads of a warp, which load 128 bytes at once if they read
/// elements that lie next to each other.
const WARP: usize = 32;

/// The threads that split the rows of a sum over columns (see [`columns`]).
const COLUMN: usize = 16;

/// The threads that share the rows of the result of a scatter_add.
const PARTS: usize = 32;

/// The most blocks of one launch.
const MAX_GRID: usize = i32::MAX as usize;

/// How a loop kernel maps its iterations to threads.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Launch {
    /// One thread per iteration of its only pass.
    Elementwise,
    /// One block of `threads` threads per outer iteration, a power of two
    /// from 32 to 256. They split the inner iterations of each pass,
    /// thread `j` running iterations `j`, `j + threads`, ... in order. With
    /// `lanes` over 1 a block runs that many outer iterations next to each
    /// other at once, each with its own `threads` threads.
    Rows { threads: usize, lanes: usize },
    /// One thread per outer iteration, which runs its passes in order.
    Threads,
    /// [`PARTS`] threads per outer iteration of a scatter_add, each with
    /// its share of the rows that the sums go to.
    Scatter,
    /// One thread per iteration of the outer loops before the ordered ones
    /// of a scan. It runs the ordered loops and keeps the state of the scan
    /// in memory of its own.
    Scan,
    /// One thread runs the whole kernel.
    Serial,
}

/// What cuBLAS gets for a GEMM with a B of weights in bf16, f16, q8, q4
/// or ternary, which it cannot multiply with an f32 A as stored, and for one with
/// a B in f32.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Widen {
    /// A and B in f32, with the rounding of any f32 GEMM.
    #[default]
    F32,
    /// A and B in f16 and the sums in f32, on the tensor cores of the GPU,
    /// for a prompt. A is first scaled by a power of two, so no value
    /// overflows, and rounded, so each product is off by up to 2^-12 of its
    /// size. A B in f16 is read where it lies and any other is
    /// unpacked. f16 holds a bf16, a q4 and a ternary value but rounds a q8 one,
    /// which doubles the error.
    F16,
    /// As [`Widen::F16`] with a q8 B in f32, for a training step.
    F16Step,
    /// As [`Widen::F16Step`], and a B in f32 is rounded to f16 too, for
    /// a training step that trains its weights, in GEMMs of at least this
    /// many products: m times n times k. The sums, and the weights and
    /// gradients in the arena, stay in f32. Weights keep their scale, and
    /// one of 65520 or more stops the step before it changes any. Any
    /// other B is scaled as A is.
    F16From(usize),
}

/// How each loop kernel of `p` runs and `None` for each GEMM, after
/// consecutive kernels that run one thread per element over the same loops
/// are merged into one and small kernels are grouped.
pub fn launches(p: &KernelProgram, layout: &Layout) -> Vec<Option<Launch>> {
    let addr = addresses(p, layout);
    let p = &prepare(p, &addr);
    p.kernels
        .iter()
        .map(|k| match &k.body {
            KernelBody::Loop(l) => Some(launch(p, &addr, l)),
            KernelBody::Gemm(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => None,
            KernelBody::Conv(_) => unreachable!("{NO_CONV}"),
        })
        .collect()
}

/// The kernels that a step launches for `p`: those of `p` joined and grouped.
pub fn joined_kernels(p: &KernelProgram, layout: &Layout) -> KernelProgram {
    prepare(p, &addresses(p, layout))
}

/// Emits the model for `p` with buffers placed by `layout` and GEMMs in
/// f32.
pub fn emit(p: &KernelProgram, layout: &Layout, opts: &Options) -> Result<CSource, CgError> {
    emit_with(p, layout, opts, Widen::F32)
}

/// Emits the model for `p` with buffers placed by `layout` and the B of
/// GEMMs widened as `widen` says.
pub fn emit_with(
    p: &KernelProgram,
    layout: &Layout,
    opts: &Options,
    widen: Widen,
) -> Result<CSource, CgError> {
    emit_sending(p, layout, opts, widen, &[])
}

/// As [`emit_with`], for a step that trains on several GPUs at once, whose
/// sums of gradients are its persistent tensors `sums`. The step sends sum
/// `i`, `sums[i]`, to the other GPUs once no later kernel reads or writes
/// it, and adds theirs to it at its end. The model has `<name>_exchange`,
/// `<name>_round`, `<name>_gather` and `<name>_leave` for that (see
/// `frugl_cuda.h`). Its gather waits until the adds are done, which the end
/// of the step does not.
pub fn emit_sending(
    p: &KernelProgram,
    layout: &Layout,
    opts: &Options,
    widen: Widen,
    sums: &[usize],
) -> Result<CSource, CgError> {
    let mut addr = addresses(p, layout);
    let arena = frugl_codegen_c::arena_bytes(p, layout);
    let host = emit_host(p, layout, opts)?;
    let wide = wide_bytes(p, widen);
    let mut p = prepare(p, &addr);
    let cache = cache::through_cache(&mut p, &mut addr);
    let p = &p;
    let n = &opts.name;
    let up = n.to_ascii_uppercase();
    // Where what waits in host memory starts in the host arena, and the GPU's
    // copy of it ends, or its cache of it starts. A model that shares the
    // arena of one where something waits needs the same header.
    let shared = Some(layout.host_at).filter(|&at| at > 0);
    let host_at = p.host.iter().map(|b| addr[b.index()]).min().or(shared);
    let (device_bytes, clamp) = match host_at {
        Some(at) => {
            let end = at + cache.bytes;
            let clamp = format!("    if (bytes > {end})\n        bytes = {end};\n");
            (end.to_string(), clamp)
        }
        None => (format!("{up}_ARENA_BYTES"), String::new()),
    };
    // The sums that the step sends after each kernel.
    let mut sent: Vec<Vec<usize>> = vec![Vec::new(); p.kernels.len()];
    for (i, &s) in sums.iter().enumerate() {
        let b = p.persistent[s];
        let uses = |k: &Arc<frugl_sched::Kernel>| k.reads_from(b) || k.writes_to(b);
        let last = (p.kernels.iter().rposition(uses))
            .ok_or_else(|| CgError(format!("no kernel adds to {}", p.buffer(b).name)))?;
        sent[last].push(i);
    }
    let send = |body: &mut String, i: usize| {
        for s in &sent[i] {
            writeln!(body, "    frugl_cuda_send(m_, {s});").unwrap();
        }
    };

    // The functions with their names and the lines of the step that run
    // the kernels.
    let mut fns: Vec<(String, String, &str)> = Vec::new();
    let mut seen: HashMap<String, String> = HashMap::new();
    let mut run = |k: kernel::Kernel| {
        let f = seen.entry(k.text).or_insert_with_key(|text| {
            let long = if k.block > BLOCK { LONG } else { "" };
            fns.push((kernel_name(text), text.clone(), long));
            kernel_name(text)
        });
        let offsets: String = k.offsets.iter().map(|o| format!(", {o}L")).collect();
        format!(
            "FRUGL_RUN({f}, {}, {}, {}{offsets});",
            k.grid, k.block, k.phases
        )
    };
    let mut body = String::new();
    // Models whose copies are made by the same launches share them, as those
    // that write replies in fewer and fewer rows do.
    let mut copies = "0".to_string();
    if !p.refresh.is_empty() {
        writeln!(body, "    if (m_->changed) {{\n        m_->changed = 0;").unwrap();
        for k in &p.refresh {
            let KernelBody::Loop(l) = &k.body else {
                return Err(CgError("a GEMM copies no params".into()));
            };
            let k = kernel::kernel(
                p,
                &addr,
                l,
                launch(p, &addr, l),
                false,
                &[],
                "FRUGL_ERR_F16",
            )?;
            writeln!(body, "        {}", run(k)).unwrap();
        }
        copies = format!("0x{:016x}ULL", hash(&body));
        writeln!(
            body,
            "        if (frugl_cuda_refreshed(m_) != FRUGL_OK)\n            return frugl_cuda_end(m_, H_, 0);\n    }}"
        )
        .unwrap();
    }
    // The launches so far, each with the lines before it. The lines after
    // the last one are in `body`.
    let mut parts: Vec<Part> = Vec::new();
    let (mut gemms, mut serial, mut fetches) = (0, 0, 0);
    // True if a kernel may have set the step status since the host last
    // read it.
    let mut unchecked = false;
    // True once a kernel has written params or state, and the weights whose
    // size a GEMM in f16 checked before that and that have not changed
    // since.
    let mut written = false;
    let mut checked: Vec<Elems> = Vec::new();
    let weights = &weights(p);
    let half_thin = by_frozen(p, weights, widen);
    let held = held(p, weights, widen);
    // True once a thin GEMM left its A in f16 in the memory of
    // `frugl_cuda_wide`.
    let mut holds = false;
    // True if the kernel before this one read A for the thin GEMM of this one
    // too.
    let mut ready = false;
    // True if the step only launches kernels, without a wait for the GPU
    // or a call to cuBLAS.
    let mut launches_only = true;
    let again = backward(p).filter(|_| scaled(p));
    let crossings = p.crossings();
    let mut next = crossings.iter().peekable();
    let mut cross = |body: &mut String, at: usize| {
        while let Some(c) = next.next_if(|c| c.at <= at) {
            let (id, takes, bytes) = (c.id, c.takes as u8, p.buffer(c.buf).bytes());
            writeln!(
                body,
                "    if (frugl_cuda_cross(m_, H_, cross_, {id}, {takes}, {}, {bytes}) != FRUGL_OK)\n        return frugl_cuda_end(m_, H_, 0);",
                addr[c.buf.index()]
            )
            .unwrap();
        }
    };
    // The copies on their way, oldest first, with their slots.
    let mut on_way: Vec<(frugl_sched::BufferId, usize)> = Vec::new();
    let mut to_host = on_way.clone();
    // The most bytes that a step reads from the disk at once.
    let on_disk = &p.host[p.host.len() - p.disk..];
    let read = p.kernels.iter().filter_map(|k| match &k.body {
        KernelBody::Fetch(f) if f.rows.is_none() && on_disk.contains(&f.from) => {
            Some(p.buffer(f.to).bytes())
        }
        _ => None,
    });
    let stage = read.max().unwrap_or(0);
    for (i, k) in p.kernels.iter().enumerate() {
        cross(&mut body, i);
        let uses = if on_way.is_empty() {
            Vec::new()
        } else {
            [k.reads(), k.writes()].concat()
        };
        on_way.retain(|&(to, slot)| {
            let needed = uses.contains(&to);
            if needed {
                writeln!(body, "    frugl_cuda_arrive(m_, {slot});").unwrap();
            }
            !needed
        });
        writeln!(body, "    /* k{i}: {} */", comment_safe(&k.label)).unwrap();
        if let Some(call) = cache.call(i) {
            writeln!(body, "    {call}").unwrap();
            unchecked = true;
            launches_only = false;
        }
        // A kernel that checks a runtime index reports a bad one in the
        // step status. No later kernel may then write params or state.
        // Until the host has read the status, a loop kernel that writes
        // them reads it first, on the GPU, and the host reads it before
        // anything else that writes them.
        let persistent = |b: frugl_sched::BufferId| p.buffer(b).kind.is_persistent();
        let stores = stores(&k.body);
        let writes = stores.iter().any(|s| persistent(s.buf));
        let on_device = match &k.body {
            KernelBody::Loop(l) => {
                let rows = matches!(launch(p, &addr, l), Launch::Rows { .. });
                // The threads of a block that wait for each other must
                // all see the same status.
                !(rows && kernel::reports(p, l))
            }
            KernelBody::Gemm(g) => gemv::fits(g),
            KernelBody::Fetch(_) | KernelBody::Attention(_) | KernelBody::Masked(_) => false,
            KernelBody::Conv(_) => unreachable!("{NO_CONV}"),
        };
        written |= writes;
        checked.retain(|c| !stores.iter().any(|s| s.overlap(c)));
        let guard = unchecked && writes && on_device;
        if unchecked && writes && !on_device {
            writeln!(
                body,
                "    if (frugl_cuda_status(m_) != FRUGL_OK)\n        return frugl_cuda_end(m_, H_, 0);"
            )
            .unwrap();
            unchecked = false;
            launches_only = false;
        }
        let touch = Touch::of(p, &addr, k);
        let indexed = match &k.body {
            KernelBody::Loop(l) => kernel::reports(p, l),
            KernelBody::Gemm(g) => g.pick.is_some(),
            _ => false,
        };
        let kernel = match &k.body {
            KernelBody::Fetch(f) => {
                fetches += 1;
                launches_only = false;
                if f.way != Way::ToGpu {
                    let landed = to_host.iter().position(|c| c.0 == f.from);
                    let full = to_host.len() == COPIES && f.way == Way::ToHost;
                    if let Some(c) = if full { Some(0) } else { landed } {
                        let (_, slot) = to_host.remove(c);
                        writeln!(body, "    frugl_cuda_landed(m_, {slot});").unwrap();
                    }
                    if f.way == Way::ToHost {
                        let slot = free_slot(&to_host);
                        to_host.push((f.from, slot));
                        let (from, at) = (p.buffer(f.from), f.first * p.buffer(f.to).dtype.size());
                        writeln!(
                            body,
                            "    frugl_cuda_put_back(m_, {slot}, H_ + {}, {}, {});",
                            addr[f.to.index()] + at as u64,
                            addr[f.from.index()],
                            from.bytes()
                        )
                        .unwrap();
                    }
                    continue;
                }
                if let Some(r) = f.rows {
                    unchecked = true;
                    writeln!(body, "    {}", rows(p, &addr, f, r)).unwrap();
                    continue;
                }
                let parts = fetch(p, &addr, f);
                let from_disk = on_disk.contains(&f.from);
                // A part from the disk goes to the GPU in one copy.
                let copies = if from_disk { 1 } else { parts.len() };
                for (to, from, n) in &parts[..copies] {
                    if on_way.len() == COPIES {
                        let (_, slot) = on_way.remove(0);
                        writeln!(body, "    frugl_cuda_arrive(m_, {slot});").unwrap();
                    }
                    let slot = free_slot(&on_way);
                    on_way.push((f.to, slot));
                    if from_disk {
                        let (scales, more) = parts.get(1).map_or((*from, 0), |s| (s.1, s.2));
                        writeln!(
                            body,
                            "    frugl_cuda_read(m_, {slot}, {to}, H_ + {from}, {n}, H_ + {scales}, {more}, {stage});"
                        )
                        .unwrap();
                        continue;
                    }
                    writeln!(
                        body,
                        "    frugl_cuda_start(m_, {slot}, {to}, H_ + {from}, {n});"
                    )
                    .unwrap();
                }
                continue;
            }
            KernelBody::Loop(l) => {
                let launch = launch(p, &addr, l);
                serial += (launch == Launch::Serial) as usize;
                unchecked |= kernel::reports(p, l);
                let unread = match launch {
                    Launch::Rows { .. } => unread(p, i, l),
                    _ => Vec::new(),
                };
                kernel::kernel(p, &addr, l, launch, guard, &unread, error(again, i))?
            }
            KernelBody::Conv(_) => unreachable!("{NO_CONV}"),
            KernelBody::Gemm(g) => {
                gemms += 1;
                unchecked |= g.pick.is_some();
                if !gemv::fits(g) {
                    // Rounding weights to f16 finds those too large for it.
                    // That must stop the step before any kernel writes
                    // params, so weights that were not read as B by then, or
                    // that changed since, are scaled, which holds any value.
                    let b = Elems::of_b(g);
                    let keep = weights[g.b.buf.index()] && (!written || checked.contains(&b));
                    if keep && g.b.dtype == DType::F32 && half(g, widen) != 0 {
                        checked.push(b);
                        unchecked = true;
                    }
                    let call = if thin(g, widen) {
                        // Not if D is still on its way.
                        let next = (p.kernels.get(i + 1)).and_then(|k| match &k.body {
                            KernelBody::Gemm(d) if both(g, d) && thin(d, widen) => Some(d),
                            _ => None,
                        });
                        let next = next.filter(|d| {
                            crossings.iter().all(|c| c.at != i + 1)
                                && on_way.iter().all(|(to, _)| *to != d.b.buf)
                        });
                        let ready = std::mem::replace(&mut ready, next.is_some());
                        let known = half_thin.then_some(held[i]);
                        holds |= half_thin;
                        tiles(&addr, g, next, ready, known)?
                    } else {
                        gemm(p, weights, &addr, g, widen, keep, held[i])?
                    };
                    writeln!(body, "    {call}").unwrap();
                    send(&mut body, i);
                    launches_only = false;
                    continue;
                }
                gemv::kernel(p, &addr, g, guard)?
            }
            KernelBody::Attention(a) => attention::kernel(&addr, a)?,
            KernelBody::Masked(a) => masked::kernel(&addr, a)?,
        };
        parts.push(Part {
            lines: std::mem::take(&mut body),
            kernel,
            touch,
            indexed,
        });
        send(&mut body, i);
    }
    cross(&mut body, p.kernels.len());

    // The states through which the host and a step that is queued ahead
    // talk, if the step can be.
    let ahead = reported(p).filter(|_| launches_only && crossings.is_empty());
    let launches = match ahead.is_some() && sums.is_empty() {
        true => together(parts),
        false => (parts.into_iter().map(|p| (p.lines, p.kernel))).collect(),
    };
    let launches: String = (launches.into_iter())
        .map(|(lines, k)| format!("{lines}    {}\n", run(k)))
        .collect();
    body.insert_str(0, &launches);

    let mut s = String::new();
    let w = &mut s;
    writeln!(
        w,
        "/* {n}.cu: generated by frugl. Do not edit.\n   {} kernels: {gemms} GEMMs and {} loop kernels, {serial} of them on one thread,\n   in {} functions. frugl_cuda.h says how to build this file. */\n",
        p.kernels.len(),
        p.kernels.len() - gemms - fetches,
        fns.len()
    )
    .unwrap();
    if let Some(at) = host_at.filter(|_| p.cache > 0) {
        writeln!(w, "#define FRUGL_CUDA_HOST_AT {at}").unwrap();
    }
    writeln!(w, "#include \"frugl_cuda.h\"\n").unwrap();
    writeln!(w, "#if defined(__cplusplus)\nextern \"C\" {{\n#endif\n").unwrap();
    writeln!(w, "#include \"{n}.h\"\n").unwrap();
    writeln!(
        w,
        "/* Makes the GPU's copy of an arena `bytes` long, unless it is longer,\n   so that the models that share the arena never grow it. Returns 0, or\n   FRUGL_ERR_GPU if the GPU has no room. */\nint {n}_reserve(void *arena, size_t bytes);\n\n/* Frees what the GPU holds of an arena. Call it before freeing or\n   reusing an arena that ran a step. */\nvoid {n}_release(void *arena);\n\n/* Makes GPU `gpu` the one that the calling thread's steps run on.\n   frugl_cuda.h says when. Returns 0, or FRUGL_ERR_GPU. */\nint {n}_device(int gpu);\n\n/* {n}_persistent_data for a caller that only reads the tensor, so the next\n   step does not upload it again. */\nconst void *{n}_persistent_read({n}_model *model, int i);\n\n/* Copies `bytes` within persistent tensor i, from byte `from` to byte `to`,\n   which do not overlap, on the GPU. Returns 0, or FRUGL_ERR_GPU. */\nint {n}_move({n}_model *model, int i, size_t to, size_t from, size_t bytes);\n"
    )
    .unwrap();
    if host_at.is_some() {
        writeln!(
            w,
            "/* For frugl's trainer, which keeps little of a tensor in host memory:\n   {n}_read gives `n` bytes of persistent tensor i, from byte `from` on, for\n   reading only, {n}_forget gives their host memory back and {n}_take moves\n   them to the GPU after the caller wrote them. */\nconst void *{n}_read({n}_model *model, int i, size_t from, size_t n);\nvoid {n}_forget({n}_model *model, int i, size_t from, size_t n);\nint {n}_take({n}_model *model, int i, size_t from, size_t n);\n"
        )
        .unwrap();
    }
    if ahead.is_some() {
        writeln!(
            w,
            "/* For frugl's text generation, and not part of the API of {n}.h. The\n   step takes nothing from the host and only launches kernels, so the\n   caller can queue a step before the one before it is done. {n}_queue\n   starts a step and returns. {n}_finish waits for the oldest step\n   queued. Each returns FRUGL_OK or FRUGL_ERR_GPU, and {n}_error says\n   whether a kernel failed. frugl_cuda.h says how the caller and the\n   steps talk through the model's i32 states of one element. */\nint {n}_queue(uint8_t *H_);\nint {n}_finish(uint8_t *H_);\n"
        )
        .unwrap();
    }
    if !sums.is_empty() {
        writeln!(
            w,
            "void *{n}_exchange(void *arena, void *shared, int me, int devices);\nint {n}_round(void *arena, int round, int batches);\nint {n}_gather(void *arena);\nvoid {n}_leave(void *arena);\n"
        )
        .unwrap();
    }
    w.push_str(&host.source);
    w.push_str(&cache.tables);
    writeln!(w, "#if defined(__cplusplus)\n}}\n#endif\n").unwrap();
    // The host code needs only their names.
    writeln!(w, "#if defined(FRUGL_CUDA_HOST)").unwrap();
    for (f, ..) in &fns {
        writeln!(w, "static struct frugl_cuda_fn {f} = {{\"{f}\", NULL}};").unwrap();
    }
    writeln!(w, "#else\n").unwrap();
    for (f, text, long) in &fns {
        writeln!(w, "{KERNEL}{long}{f}{text}").unwrap();
    }
    writeln!(w, "#endif\n").unwrap();

    if ahead.is_some() {
        writeln!(
            w,
            "/* Launches the kernels of a step. */\nstatic void {n}_launch(frugl_cuda_model *m_)\n{{\n    uint8_t *A_ = m_->dev;\n    (void)A_;"
        )
        .unwrap();
        w.push_str(&body);
        writeln!(w, "}}\n").unwrap();
        body = format!("    {n}_launch(m_);\n");
    }
    writeln!(
        w,
        "float {n}_step_v({n}_model *model, const void *const *inputs, const float *scalars)\n{{"
    )
    .unwrap();
    writeln!(w, "    uint8_t *H_ = (uint8_t *)model;").unwrap();
    writeln!(
        w,
        "    frugl_cuda_model *m_ = frugl_cuda_begin(H_, {device_bytes}, {up}_NUM_PERSISTENT,\n                                            persistent_offset, {n}_persistent, {copies});"
    )
    .unwrap();
    writeln!(w, "    uint8_t *A_;").unwrap();
    if p.inputs.is_empty() {
        writeln!(w, "    (void)inputs;").unwrap();
    }
    if p.scalars.is_empty() {
        writeln!(w, "    (void)scalars;").unwrap();
    }
    writeln!(w, "    if (!m_)\n        return NAN;").unwrap();
    writeln!(w, "    A_ = m_->dev;\n    (void)A_;").unwrap();
    if holds {
        // At once, since growing it later would lose what it holds.
        writeln!(w, "    frugl_cuda_wide(m_, {});", wide / 4).unwrap();
    }
    if let Some(at) = host_at.filter(|_| !p.host.is_empty()) {
        // The GPU copies nothing straight from the disk.
        let end = on_disk.first().map_or(arena, |b| addr[b.index()]);
        if at < end {
            writeln!(w, "    frugl_cuda_pin(m_, H_ + {at}, {});", end - at).unwrap();
        }
        if end < arena {
            writeln!(w, "    frugl_cuda_unmap(H_ + {end}, {});", arena - end).unwrap();
        }
    }
    if !crossings.is_empty() {
        writeln!(w, "{}", frugl_codegen_c::cross_decl(p)).unwrap();
    }
    for (i, &b) in p.inputs.iter().enumerate() {
        if crossings.iter().any(|c| c.buf == b) {
            continue;
        }
        writeln!(
            w,
            "    frugl_cuda_upload(m_, {}, inputs[{i}], {});",
            addr[b.index()],
            p.buffer(b).bytes()
        )
        .unwrap();
    }
    for (i, &b) in p.scalars.iter().enumerate() {
        writeln!(
            w,
            "    frugl_cuda_upload(m_, {}, &scalars[{i}], sizeof(float));",
            addr[b.index()]
        )
        .unwrap();
    }
    w.push_str(&body);
    // The output returned by the step: one named `loss` holding one f32.
    let loss = p
        .outputs
        .iter()
        .find(|(name, b)| {
            let b = p.buffer(*b);
            name == "loss" && b.dtype == DType::F32 && b.elems == 1
        })
        .map_or(0, |(_, b)| addr[b.index()]);
    writeln!(w, "    return frugl_cuda_end(m_, H_, {loss});\n}}\n").unwrap();

    writeln!(
        w,
        "int {n}_error(const {n}_model *model)\n{{\n    return *(const int *)model;\n}}\n"
    )
    .unwrap();
    writeln!(
        w,
        "const void *{n}_output(const {n}_model *model, int i)\n{{\n    if (i < 0 || i >= {up}_NUM_OUTPUTS)\n        return NULL;\n    return frugl_cuda_output((uint8_t *)model, output_offset[i], {n}_outputs[i].bytes);\n}}\n"
    )
    .unwrap();
    let data = format!(
        "frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],\n                                 {n}_persistent[i].bytes, "
    );
    writeln!(
        w,
        "void *{n}_persistent_data({n}_model *model, int i)\n{{\n    if (i < 0 || i >= {up}_NUM_PERSISTENT)\n        return NULL;\n    return {data}1);\n}}\n"
    )
    .unwrap();
    writeln!(
        w,
        "const void *{n}_persistent_read({n}_model *model, int i)\n{{\n    if (i < 0 || i >= {up}_NUM_PERSISTENT)\n        return NULL;\n    return {data}0);\n}}\n"
    )
    .unwrap();
    if host_at.is_some() {
        writeln!(
            w,
            "const void *{n}_read({n}_model *model, int i, size_t from, size_t n)\n{{\n    return frugl_cuda_part((uint8_t *)model, persistent_offset[i], from, n);\n}}\n\nvoid {n}_forget({n}_model *model, int i, size_t from, size_t n)\n{{\n    frugl_cuda_drop((uint8_t *)model, persistent_offset[i], from, n);\n}}\n\nint {n}_take({n}_model *model, int i, size_t from, size_t n)\n{{\n    return frugl_cuda_take((uint8_t *)model, persistent_offset[i], {n}_persistent[i].bytes,\n                           from, n);\n}}\n"
        )
        .unwrap();
    }
    writeln!(
        w,
        "int {n}_move({n}_model *model, int i, size_t to, size_t from, size_t bytes)\n{{\n    return frugl_cuda_move((uint8_t *)model, persistent_offset[i], to, from, bytes);\n}}\n"
    )
    .unwrap();
    writeln!(
        w,
        "int {n}_save(const {n}_model *model, const char *path)\n{{\n    const uint8_t *data[{up}_NUM_PERSISTENT + 1];\n    int i;\n    for (i = 0; i < {up}_NUM_PERSISTENT; i++) {{\n        data[i] = (const uint8_t *){data}0);\n        if (!data[i])\n            return -1;\n    }}\n    return frugl_save(path, {n}_persistent, {up}_NUM_PERSISTENT, data);\n}}\n"
    )
    .unwrap();
    writeln!(
        w,
        "int {n}_load({n}_model *model, const char *path)\n{{\n    uint8_t *data[{up}_NUM_PERSISTENT + 1];\n    int i;\n    for (i = 0; i < {up}_NUM_PERSISTENT; i++) {{\n        data[i] = (uint8_t *){data}1);\n        if (!data[i])\n            return -1;\n    }}\n    return frugl_load(path, {n}_persistent, {up}_NUM_PERSISTENT, data);\n}}\n"
    )
    .unwrap();
    writeln!(
        w,
        "int {n}_reserve(void *arena, size_t bytes)\n{{\n{clamp}    return frugl_cuda_arena((uint8_t *)arena, bytes) ? FRUGL_OK : FRUGL_ERR_GPU;\n}}\n\nvoid {n}_release(void *arena)\n{{\n    frugl_cuda_release((uint8_t *)arena);\n}}\n\nint {n}_device(int gpu)\n{{\n    return frugl_cuda_device(gpu);\n}}"
    )
    .unwrap();
    if let Some(states) = ahead {
        // The last entry is a 0, since C has no empty table.
        let places: String = (states.iter())
            .map(|b| format!("{}, ", addr[b.index()]))
            .collect();
        let count = states.len();
        writeln!(
            w,
            "\n/* The byte offsets of the i32 states of one element. */\nstatic const size_t reported_[] = {{{places}0}};\n\nint {n}_queue(uint8_t *H_)\n{{\n    frugl_cuda_model *m_ = frugl_cuda_queue(H_, {up}_ARENA_BYTES, {up}_NUM_PERSISTENT,\n                                            persistent_offset, {n}_persistent, {copies},\n                                            reported_, {count});\n    if (!m_)\n        return FRUGL_ERR_GPU;\n    {n}_launch(m_);\n    return frugl_cuda_queued(m_, reported_, {count});\n}}\n\nint {n}_finish(uint8_t *H_)\n{{\n    return frugl_cuda_finish(H_, reported_, {count});\n}}"
        )
        .unwrap();
    }

    if !sums.is_empty() {
        let list: String = sums.iter().map(|s| format!("{s}, ")).collect();
        writeln!(
            w,
            "\n/* For frugl's training on several GPUs, and not part of the API of\n   {n}.h: frugl_cuda.h says how these work together. */\nstatic const int sums_[] = {{{list}}};\n\nvoid *{n}_exchange(void *arena, void *shared, int me, int devices)\n{{\n    return frugl_cuda_exchange_new((uint8_t *)arena, {device_bytes}, shared, me, devices,\n                                   {}, sums_, persistent_offset, {n}_persistent);\n}}\n\nint {n}_round(void *arena, int round, int batches)\n{{\n    return frugl_cuda_round((uint8_t *)arena, round, batches);\n}}\n\nint {n}_gather(void *arena)\n{{\n    frugl_cuda_model *m = FRUGL_CUDA_SLOT(arena);\n    if (!m)\n        return FRUGL_ERR_GPU;\n    frugl_cuda_gather(m, 0);\n    frugl_cuda_settle(m, 1);\n    return frugl_cuda_status(m);\n}}\n\nvoid {n}_leave(void *arena)\n{{\n    frugl_cuda_leave((uint8_t *)arena);\n}}",
            sums.len()
        )
        .unwrap();
    }

    let mut files = host.files;
    for (name, text) in [("frugl_cuda.h", HOST), ("frugl_driver.h", DRIVER)] {
        let text = header(text, host_at.is_some(), p.disk > 0, p.cache > 0);
        files.push((name.into(), text));
    }
    files.push((format!("{n}.cu"), s));
    Ok(CSource { files })
}

/// Most states that a queued step reports, `FRUGL_CUDA_REPORT` in the host.
const REPORT: usize = 7;

/// The i32 states of one element of `p`, if a step of `p` takes nothing
/// from the host and has few enough of them to report: a caller may then
/// queue a step before the one before it is done, and reads from them what
/// each step did (see `frugl_cuda.h`). The model that generates text one
/// token at a time and picks each token itself is such a model. Its states
/// of one i32 are the token it feeds next and its position.
fn reported(p: &KernelProgram) -> Option<Vec<frugl_sched::BufferId>> {
    let small = |b: &&frugl_sched::BufferId| {
        let b = p.buffer(**b);
        b.kind == frugl_sched::BufKind::State && b.dtype == DType::I32 && b.elems == 1
    };
    let states: Vec<_> = p.persistent.iter().filter(small).copied().collect();
    let ok = p.inputs.is_empty() && p.scalars.is_empty() && states.len() <= REPORT;
    ok.then_some(states)
}

/// The input that holds limit `l` of `g`, if the cuBLAS call of `g` stops
/// at it: the host reads an input from the caller's memory. Reading any
/// other limit would wait for the GPU, and a B in bf16, q8 or q4 holds
/// weights and no cache.
fn host_limit(p: &KernelProgram, g: &Gemm, l: &Limit) -> Option<usize> {
    let cache = matches!(g.b.dtype, DType::F32 | DType::F16);
    p.inputs.iter().position(|&b| cache && b == l.buf)
}

/// True if `g` reads nothing of A past its limit along k.
fn stops_along_k(p: &KernelProgram, g: &Gemm) -> bool {
    match &g.k_limit {
        Some(_) if gemv::fits(g) => !g.tb,
        Some(l) => host_limit(p, g, l).is_some(),
        None => false,
    }
}

/// The buffers that row kernel `i` of `p`, `l`, stores in a pass with a
/// limit and that nothing reads past it, so the pass need not store the
/// zeros there. Such a buffer is a temp whose rows the pass fills along
/// its inner loop, as a softmax fills the scores of an attention. Its only
/// readers are passes of `l` with the same limit and GEMMs that take it as
/// an A with the same rows and stop at the same limit along k: the GEMM of
/// the scores and the cached values.
fn unread(p: &KernelProgram, i: usize, l: &LoopNest) -> Vec<frugl_sched::BufferId> {
    let mut out = Vec::new();
    for pass in &l.passes {
        let (Some(limit), [t]) = (pass.limit, &pass.inner[..]) else {
            continue;
        };
        let t = *t as isize;
        for s in &pass.stores {
            let x = s.access.buf;
            let rows = |offset: isize, strides: &[isize]| {
                (offset - s.access.offset) % t == 0 && strides.iter().all(|d| d % t == 0)
            };
            let temp = p.buffer(x).kind == frugl_sched::BufKind::Temp
                && p.outputs.iter().all(|(_, b)| *b != x);
            let along = |a: &Access| {
                let last = a.strides.split_last();
                a.index.is_none() && last.is_some_and(|(&d, outer)| d == 1 && rows(a.offset, outer))
            };
            let filled = along(&s.access);
            let own = l.passes.iter().all(|q| {
                let same = (q.limit, &q.inner) == (pass.limit, &pass.inner);
                q.accesses()
                    .filter(|a| a.buf == x)
                    .all(|a| same && along(a))
            });
            let others = p.kernels.iter().enumerate().all(|(j, k)| {
                j == i
                    || !k.reads_from(x)
                    || match &k.body {
                        KernelBody::Gemm(g) => {
                            g.a.buf == x
                                && g.b.buf != x
                                && g.c.buf != x
                                && !g.ta
                                && (g.k as isize, g.a.ld as isize) == (t, t)
                                && rows(g.a.offset as isize, &[g.a.batch_stride as isize])
                                && g.k_limit == Some(limit)
                                && stops_along_k(p, g)
                        }
                        KernelBody::Loop(_)
                        | KernelBody::Conv(_)
                        | KernelBody::Fetch(_)
                        | KernelBody::Attention(_)
                        | KernelBody::Masked(_) => false,
                    }
            });
            if temp && filled && own && others && !out.contains(&x) {
                out.push(x);
            }
        }
    }
    out
}

/// Elements of a buffer from the first to the last that a kernel reads or
/// writes there.
#[derive(Clone, PartialEq, Debug)]
struct Elems {
    buf: frugl_sched::BufferId,
    first: isize,
    last: isize,
}

impl Elems {
    /// The B of `g`, which has one batch.
    fn of_b(g: &Gemm) -> Elems {
        let (rows, cols) = if g.tb { (g.n, g.k) } else { (g.k, g.n) };
        let first = g.b.offset as isize;
        Elems {
            buf: g.b.buf,
            first,
            last: first + ((rows - 1) * g.b.ld + cols - 1) as isize,
        }
    }

    fn overlap(&self, other: &Elems) -> bool {
        self.buf == other.buf && self.first <= other.last && other.first <= self.last
    }
}

/// What a kernel stores. One that stores at a runtime index, and a GEMM,
/// may store anywhere in the buffer.
fn stores(k: &KernelBody) -> Vec<Elems> {
    let whole = |buf| Elems {
        buf,
        first: 0,
        last: isize::MAX,
    };
    let l = match k {
        KernelBody::Gemm(g) => return vec![whole(g.c.buf)],
        KernelBody::Fetch(f) if f.way == Way::Landed => return Vec::new(),
        KernelBody::Fetch(f) => return vec![whole(f.to)],
        KernelBody::Attention(a) => return vec![whole(a.c.buf)],
        KernelBody::Masked(a) => return a.writes.iter().map(|w| whole(w.0.buf)).collect(),
        KernelBody::Conv(_) => unreachable!("{NO_CONV}"),
        KernelBody::Loop(l) => l,
    };
    let of = |pass: &frugl_sched::Pass, a: &Access| {
        if a.index.is_some() {
            return whole(a.buf);
        }
        let mut to = whole(a.buf);
        (to.first, to.last) = (a.offset, a.offset);
        for (&n, &stride) in l.outer.iter().chain(&pass.inner).zip(&a.strides) {
            let far = (n as isize - 1) * stride;
            to.first += far.min(0);
            to.last += far.max(0);
        }
        to
    };
    (l.passes.iter())
        .flat_map(|pass| pass.stores.iter().map(move |s| of(pass, &s.access)))
        .collect()
}

/// The header `text` for a step. Only one with weights in host memory gets
/// the lines about them, and only one with weights on the disk or that caches
/// experts on the GPU those about that. So the code of any other step is as it
/// was before these came, and what it compiled to stays in the cache.
fn header(text: &str, waiting: bool, disk: bool, caching: bool) -> String {
    let mut kept = true;
    let lines = text.split_inclusive('\n').filter(|line| {
        let mark = match line.trim_end_matches(['\\', '\n', ' ']).trim_start() {
            "/* Only with weights in host memory: */" => Some(waiting),
            "/* Only with weights on the disk: */" => Some(disk),
            "/* Only with a cache of experts: */" => Some(caching),
            "/* Always: */" => Some(true),
            _ => None,
        };
        kept = mark.unwrap_or(kept);
        mark.is_none() && kept
    });
    lines.collect()
}

/// Most copies from host memory on their way at once, and as many back,
/// `FRUGL_CUDA_COPIES` in the host.
const COPIES: usize = 16;

/// A slot that none of the copies `on_way` has.
fn free_slot(on_way: &[(frugl_sched::BufferId, usize)]) -> usize {
    let free = |s: &usize| on_way.iter().all(|(_, taken)| taken != s);
    (0..COPIES).find(free).expect("a slot is free")
}

/// The copies of `f`: where to, where from and how many bytes. The scales of
/// quantized values lie after all the codes of a buffer, so they are a copy of
/// their own.
fn fetch(p: &KernelProgram, addr: &[u64], f: &Fetch) -> Vec<(u64, u64, u64)> {
    let (from, to) = (p.buffer(f.from), p.buffer(f.to));
    let (src, dst, q) = (addr[f.from.index()], addr[f.to.index()], to.dtype);
    if q.is_quantized() {
        let codes = q.code_bytes(to.elems);
        let scales = src + q.code_bytes(from.elems) + q.scale_bytes(f.first);
        vec![
            (dst, src + q.code_bytes(f.first), codes),
            (dst + codes, scales, to.bytes() - codes),
        ]
    } else {
        vec![(dst, src + (f.first * q.size()) as u64, to.bytes())]
    }
}

/// The call that copies the rows `r` that `f` fetches.
fn rows(p: &KernelProgram, addr: &[u64], f: &Fetch, r: Rows) -> String {
    let (from, to) = (p.buffer(f.from), addr[f.to.index()]);
    let (src, q, row) = (addr[f.from.index()], from.dtype, from.elems / r.bound);
    let (codes, scales) = match q.is_quantized() {
        true => (q.code_bytes(row), q.scale_bytes(row)),
        false => (q.bytes(row), 0),
    };
    let by = src + r.bound as u64 * codes;
    let input = p.inputs.iter().position(|&b| b == r.at);
    let input = input.expect("the planner checked that it is an input");
    format!(
        "frugl_cuda_rows(m_, {to}, H_ + {src}, {codes}, H_ + {by}, {scales}, (const int32_t *)inputs[{input}], {}, {});",
        p.buffer(r.at).elems,
        r.bound
    )
}

/// The call that runs `g`, with its operands as byte offsets in the arena.
/// It stops at a limit of `g` that is an input, such as the position that
/// a KV cache is filled up to (see [`host_limit`]). An f32 B that is
/// rounded to f16 gets a scale of its own unless `keep` is set. With `known`
/// an earlier GEMM left A in f16 (see [`held`]).
fn gemm(
    p: &KernelProgram,
    weights: &[bool],
    addr: &[u64],
    g: &Gemm,
    widen: Widen,
    keep: bool,
    known: bool,
) -> Result<String, CgError> {
    check_dims(g)?;
    if let Some(i) = g.pick.as_ref().filter(|_| gemv::sorts(g)) {
        let (kind, b, s) = b_of(p, addr, g)?;
        let at = |m: &frugl_sched::Matrix| addr[m.buf.index()] + 4 * m.offset as u64;
        // The values between two rows, of one batch or of two.
        let apart = |m: &frugl_sched::Matrix| if g.m == 1 { m.batch_stride } else { m.ld };
        return Ok(format!(
            "frugl_cuda_gemm_picked(m_, {}, {kind}, {}, {}, {}, {}, {}, {}, {}, {}, {b}, {s}, {}, {}, {}, {}, {}, {}, {});",
            half(g, widen),
            g.tb as u8,
            g.batch,
            g.m,
            g.n,
            g.k,
            float(g.alpha),
            at(&g.a),
            apart(&g.a),
            g.b.ld,
            g.b.batch_stride,
            at(&g.c),
            apart(&g.c),
            addr[i.buf.index()] + 4 * i.offset as u64,
            i.stride,
            i.bound
        ));
    }
    // cuBLAS reads the B of each batch a fixed stride after the last.
    if g.pick.is_some() {
        return Err(CgError(format!(
            "a GEMM of {} x {}x{}x{} picks its B from a table and has more than {} rows, \
             which the CUDA backend does not support yet",
            g.batch,
            g.m,
            g.n,
            g.k,
            gemv::ROWS
        )));
    }
    let operand = |m: &Matrix| {
        format!(
            "{}, {}, {}",
            addr[m.buf.index()] + m.offset as u64 * m.dtype.size() as u64,
            m.ld,
            m.batch_stride
        )
    };
    let half_c = (g.c.dtype == DType::F16) as u8;
    if half_c == 1 && g.factors.is_none() && g.b.dtype == DType::F32 {
        return Ok(format!(
            "frugl_cuda_gemm_rounded(m_, {}, {}, {}, {}, {}, {}, {}, {}, {}, {});",
            g.ta as u8,
            g.tb as u8,
            g.m,
            g.n,
            g.k,
            float(g.alpha),
            matrix(addr, &g.a),
            matrix(addr, &g.b),
            float(g.beta),
            matrix(addr, &g.c)
        ));
    }
    if let Some(f) = g.factors {
        let both = [&g.a, &g.b].iter().all(|m| m.dtype == DType::F16);
        if g.batch != 1 && !both || g.limits().next().is_some() {
            return Err(CgError(
                "a GEMM of one stored f16 operand has one batch, and no such GEMM has a limit"
                    .into(),
            ));
        }
        if g.batch != 1 {
            return Ok(format!(
                "frugl_cuda_gemm_batch(m_, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {half_c});",
                g.ta as u8,
                g.tb as u8,
                g.batch,
                g.m,
                g.n,
                g.k,
                addr[f.index()],
                operand(&g.a),
                operand(&g.b),
                operand(&g.c)
            ));
        }
        let matrix = |m| matrix(addr, m);
        let mut last = format!(", {half_c}");
        let (callee, b) = match (g.a.dtype, g.b.dtype) {
            (DType::F16, DType::F16) => ("halves(m_, ".to_string(), matrix(&g.b)),
            (_, DType::F16) => {
                last.clear();
                ("stored_b(m_, ".to_string(), matrix(&g.b))
            }
            _ => {
                let (kind, b, s) = b_of(p, addr, g)?;
                let b = format!("{b}, {s}, {}", g.b.ld);
                (format!("stored_a(m_, {kind}, "), b)
            }
        };
        return Ok(format!(
            "frugl_cuda_gemm_{callee}{}, {}, {}, {}, {}, {}, {}, {b}, {}{last});",
            g.ta as u8,
            g.tb as u8,
            g.m,
            g.n,
            g.k,
            addr[f.index()],
            matrix(&g.a),
            matrix(&g.c)
        ));
    }
    let dim = |n: usize, l: &Option<Limit>| match l.and_then(|l| Some((host_limit(p, g, &l)?, l))) {
        Some((i, l)) => format!(
            "frugl_limit(((const int32_t *)inputs[{i}])[{}], {n})",
            l.offset
        ),
        None => n.to_string(),
    };
    // A B in bf16 or quantized has a GEMM of its own, which takes the offsets
    // of B's first value or code and of its block's scale.
    let q = g.b.dtype;
    let half = half(g, widen);
    let narrow = |half: usize| -> Result<_, CgError> {
        let (kind, b, s) = b_of(p, addr, g)?;
        Ok((
            format!("frugl_cuda_gemm_narrow(m_, {half}, {kind}, "),
            format!("{b}, {s}, {}, {}", g.b.ld, g.b.batch_stride),
        ))
    };
    let (callee, b) = match q {
        DType::F32 if half != 0 => narrow(if keep { half } else { 2 })?,
        DType::F32 => ("frugl_cuda_gemm(m_, ".to_string(), operand(&g.b)),
        // cuBLAS reads weights in f16 where they lie. A cache has a
        // limit and many batches, and is widened.
        DType::F16 if (half != 0 || half_c == 1) && weights[g.b.buf.index()] => {
            ("frugl_cuda_gemm_half(m_, ".to_string(), operand(&g.b))
        }
        DType::F16 => ("frugl_cuda_gemm_f16(m_, ".to_string(), operand(&g.b)),
        _ => narrow(half)?,
    };
    let known = match callee.split('(').next() {
        Some("frugl_cuda_gemm_half") => format!(", {}, {half_c}", known as u8),
        Some("frugl_cuda_gemm_narrow") => format!(", {}", known as u8),
        _ => String::new(),
    };
    Ok(format!(
        "{callee}{}, {}, {}, {}, {}, {}, {}, {}, {b}, {}, {}{known});",
        g.ta as u8,
        g.tb as u8,
        g.batch,
        g.m,
        dim(g.n, &g.n_limit),
        dim(g.k, &g.k_limit),
        float(g.alpha),
        operand(&g.a),
        float(g.beta),
        operand(&g.c)
    ))
}

/// Refuses a GEMM that is too large for the `int`s that cuBLAS takes.
fn check_dims(g: &Gemm) -> Result<(), CgError> {
    let dims = [g.batch, g.m, g.n, g.k, g.a.ld, g.b.ld, g.c.ld];
    if dims.iter().any(|&d| d > i32::MAX as usize) {
        return Err(CgError(format!(
            "a GEMM of {} x {}x{}x{} is too large for cuBLAS",
            g.batch, g.m, g.n, g.k
        )));
    }
    Ok(())
}

/// `v` as C writes it.
fn float(v: f32) -> String {
    frugl_codegen_c::expr::literal(v as f64, DType::F32)
}

/// The byte offset in the arena of the first element of `m` and its `ld`.
fn matrix(addr: &[u64], m: &Matrix) -> String {
    let at = addr[m.buf.index()] + m.offset as u64 * m.dtype.size() as u64;
    format!("{at}, {}", m.ld)
}

/// True if `g` is A B or A^T D for at most 32 columns and an A of at least 512
/// in f32, where cuBLAS would spend its time on reading A. `frugl_cuda_thin`
/// rounds A to f16 for it in a step with frozen weights that are multiplied in
/// f16 (see [`by_frozen`]), and `frugl_cuda_tiles` sums its products in f32 in
/// any other. They always do, together with another GEMM or alone, so that a
/// plan in a budget, which can move the two apart, gets the same bits.
fn thin(g: &Gemm, widen: Widen) -> bool {
    let cols = if g.ta { g.m } else { g.k };
    let plain = g.batch == 1 && g.pick.is_none() && g.factors.is_none();
    plain
        && cols >= 512
        && !gemv::fits(g)
        && (g.limits().next().is_none() && !g.tb && g.beta == 0.0 && g.n <= 32)
        && [&g.a, &g.b, &g.c].iter().all(|m| m.dtype == DType::F32)
        && half(g, widen) == 0
}

/// True if `g` multiplies an A in f32 or f16 by frozen weights in f16. Trained
/// weights have a copy in f16 only for large GEMMs, so they do not count.
fn frozen(p: &KernelProgram, weights: &[bool], g: &Gemm, widen: Widen) -> bool {
    let kept = p.buffer(g.b.buf).kind == frugl_sched::BufKind::Copy;
    let narrow = g.b.dtype != DType::F32 && half(g, widen) != 0;
    narrow && !gemv::fits(g) && !kept && weights[g.b.buf.index()]
}

/// True if a GEMM of `p` multiplies by [`frozen`] weights, so that its step
/// rounds activations and gradients to f16.
fn by_frozen(p: &KernelProgram, weights: &[bool], widen: Widen) -> bool {
    let gemm =
        |k: &Arc<Kernel>| matches!(&k.body, KernelBody::Gemm(g) if frozen(p, weights, g, widen));
    p.kernels.iter().any(gemm)
}

/// Whether each kernel of `p` is a GEMM that reads its A where the last
/// [`thin`] GEMM left it in f16: the other factor of a LoRA or the [`frozen`]
/// weights, and no kernel changed it in between.
fn held(p: &KernelProgram, weights: &[bool], widen: Widen) -> Vec<bool> {
    if !by_frozen(p, weights, widen) {
        return vec![false; p.kernels.len()];
    }
    let mut last: Option<Stored> = None;
    let mut of = |k: &Arc<Kernel>| {
        let mut known = false;
        if let KernelBody::Gemm(g) = &k.body {
            let (a, thin) = (tiles_of(g).0, thin(g, widen));
            // The factors that are stored with A are for these.
            let plain = g.alpha == 1.0 && (g.beta == 0.0 || g.beta == 1.0);
            known = a.is_some() && a == last && (thin || plain && frozen(p, weights, g, widen));
            if thin {
                last = a;
            }
        }
        last = last.filter(|a| !k.writes_to(a.2));
        known
    };
    p.kernels.iter().map(&mut of).collect()
}

/// The A of a GEMM as stored: its rows, its columns, its buffer, its first
/// element and the distance between two rows.
type Stored = (usize, usize, frugl_sched::BufferId, usize, usize);

/// The A of `g`, if it is one matrix in f32, and the columns of its C.
fn tiles_of(g: &Gemm) -> (Option<Stored>, usize) {
    let (rows, cols) = if g.ta { (g.k, g.m) } else { (g.m, g.k) };
    let a = (rows, cols, g.a.buf, g.a.offset, g.a.ld);
    let one = g.batch == 1 && g.a.dtype == DType::F32;
    (one.then_some(a), g.n)
}

/// True if one pass over their A can sum the products of `g` and the `next`
/// GEMM.
fn both(g: &Gemm, next: &Gemm) -> bool {
    !g.ta && next.ta && tiles_of(g) == tiles_of(next) && g.c.buf != next.b.buf
}

/// The calls that run the [`thin`] GEMM `g` and read A for the `next` one too.
/// It was read for `g` already if that is `ready`. The products are of f16
/// values if `known` says whether A is [`held`].
fn tiles(
    addr: &[u64],
    g: &Gemm,
    next: Option<&Gemm>,
    ready: bool,
    known: Option<bool>,
) -> Result<String, CgError> {
    check_dims(g)?;
    let at = |m| matrix(addr, m);
    let none = || "0, 0".to_string();
    let (b, d) = match g.ta {
        false => (at(&g.b), next.map_or_else(none, |n| at(&n.b))),
        true => (none(), at(&g.b)),
    };
    let (rows, cols) = if g.ta { (g.k, g.m) } else { (g.m, g.k) };
    if let Some(known) = known {
        let alpha = float(g.alpha);
        let alpha_d = next.map_or(alpha.clone(), |n| float(n.alpha));
        let round = match ready {
            false => format!(
                "frugl_cuda_thin(m_, {}, {rows}, {}, {cols}, {}, {b}, {alpha}, {d}, {alpha_d}); ",
                known as u8,
                g.n,
                at(&g.a)
            ),
            true => String::new(),
        };
        return Ok(format!(
            "{round}frugl_cuda_gemm_thin(m_, {}, {}, {}, {}, {});",
            g.ta as u8,
            g.m,
            g.n,
            g.k,
            at(&g.c)
        ));
    }
    let sum = match ready {
        false => format!(
            "frugl_cuda_tiles(m_, {rows}, {}, {cols}, {}, {b}, {d}); ",
            g.n,
            at(&g.a)
        ),
        true => String::new(),
    };
    Ok(format!(
        "{sum}frugl_cuda_gemm_tiles(m_, {}, {}, {}, {}, {}, {});",
        g.ta as u8,
        g.m,
        g.n,
        g.k,
        float(g.alpha),
        at(&g.c)
    ))
}

/// How `frugl_cuda.h` names the dtype of the B of `g`, and the byte offsets
/// of B's first value or code and of the scale of its block.
fn b_of(p: &KernelProgram, addr: &[u64], g: &Gemm) -> Result<(usize, u64, u64), CgError> {
    let (at, first, q) = (addr[g.b.buf.index()], g.b.offset, g.b.dtype);
    let kind = match q {
        DType::BF16 => 0,
        DType::Q8 => 1,
        DType::Q4 => 2,
        DType::F32 => 3,
        DType::F16 => 4,
        DType::Ternary => 5,
        d => return Err(CgError(format!("a GEMM cannot multiply by {d}"))),
    };
    if !q.is_quantized() {
        return Ok((kind, at + (first * q.size()) as u64, 0));
    }
    let scales = at + q.code_bytes(p.buffer(g.b.buf).elems);
    Ok((
        kind,
        at + q.code_bytes(first),
        scales + q.scale_bytes(first),
    ))
}

/// The `half` argument of the host's GEMMs for `g`: 0 for B widened to
/// f32 and 1 for A and B in f16. The GEMMs of a batch with a B in f32, such
/// as those of attention, stay in f32: each would need copies of its own.
fn half(g: &Gemm, widen: Widen) -> usize {
    match (widen, g.b.dtype) {
        (Widen::F32, _) | (Widen::F16Step | Widen::F16From(_), DType::Q8) => 0,
        (Widen::F16From(least), DType::F32) => {
            (g.batch == 1 && g.pick.is_none() && g.work() >= least) as usize
        }
        (_, DType::F32) => 0,
        (Widen::F16 | Widen::F16Step | Widen::F16From(_), _) => 1,
    }
}

/// The buffers of `p` that hold weights, also in a copy that stays or one that
/// a step made from host memory. cuBLAS reads an f16 B there where it lies.
fn weights(p: &KernelProgram) -> Vec<bool> {
    use frugl_sched::BufKind::{Copy, Param};
    let mut holds: Vec<bool> = (p.buffers.iter())
        .map(|b| matches!(b.kind, Param | Copy))
        .collect();
    for k in p.kernels.iter().filter(|_| !p.host.is_empty()) {
        if let KernelBody::Fetch(f) = &k.body {
            holds[f.to.index()] |= p.buffer(f.from).kind == Param;
        }
    }
    holds
}

/// Bytes of GPU memory outside the arena that the GEMMs of `p` widen B
/// and store A in, as `frugl_cuda_wide` in `frugl_cuda.h` grows it for
/// `frugl_cuda_gemm_narrow`, `frugl_cuda_gemm_half`,
/// `frugl_cuda_gemm_stored_a`, `frugl_cuda_gemm_stored_b`,
/// `frugl_cuda_gemm_rounded`,
/// `frugl_cuda_gemm_f16`, `frugl_cuda_gemm_picked` and
/// `frugl_cuda_tiles`: the most that one GEMM needs, after the most that
/// `frugl_cuda_thin` holds for later ones. The memory is never freed, and the
/// models of one arena share it, so they need the most that any of them does.
/// A GEMM that stops at a limit needs at most this.
///
/// A widened slice of B is at most 16 MiB, or about four times as many rows as C has
/// where each slice adds to all of C. A in f16 grows with A: it takes 2 bytes per
/// value. A GEMM that sorts its rows keeps them and those of
/// C there too.
pub fn wide_bytes(p: &KernelProgram, widen: Widen) -> u64 {
    // FRUGL_CUDA_WIDE, and the f32 values of a frugl_cuda_factors.
    const WIDE: usize = 1 << 22;
    const FACTORS: usize = 5;
    // FRUGL_CUDA_FACTORS.
    const THIN: usize = 16;
    let weights = &weights(p);
    let half_thin = by_frozen(p, weights, widen);
    let f16 = |values: usize| values.div_ceil(8) * 4;
    // What a GEMM needs, with an A that is held or not.
    let floats = |g: &Gemm, held: bool| {
        let half = half(g, widen);
        // B's rows as stored and their length, and A in f16.
        let (rows, cols) = if g.tb { (g.n, g.k) } else { (g.k, g.n) };
        let a = f16(g.m * g.k);
        // As frugl_cuda_step. A GEMM that sorts its rows has short slices.
        let sums = if g.tb || gemv::sorts(g) { 0 } else { g.m };
        let step = match (WIDE / cols).max(4 * sums) {
            _ if sums > 0 && sums >= rows / 4 => rows,
            fits @ 8.. => fits / 8 * 8,
            fits => fits.max(1),
        };
        let sliced = step.min(rows) * cols;
        if gemv::sorts(g) {
            let rows = g.batch * g.m;
            let f16 = |values: usize| if half == 0 { values } else { f16(values) };
            // B is read where it lies in the dtype of A.
            let lies = g.b.dtype == if half == 0 { DType::F32 } else { DType::F16 };
            return f16(if lies { 0 } else { sliced })
                + f16(rows * g.k)
                + rows * (g.n + 1)
                + FACTORS;
        }
        match g.b.dtype {
            DType::F16 if held => 0,
            _ if held => f16(sliced),
            // The sums of frugl_cuda_tiles.
            _ if thin(g, widen) => g.m.div_ceil(128) * g.k.div_ceil(128) * g.n * 256,
            DType::F16 if g.a.dtype == DType::F16 => 0,
            _ if g.a.dtype == DType::F16 => f16(sliced) + FACTORS,
            DType::F16 if g.factors.is_some() => a + FACTORS,
            DType::F32 if g.c.dtype == DType::F16 => a + f16(g.k * g.n) + THIN,
            DType::F32 if half == 0 => 0,
            DType::F16 if (half != 0 || g.c.dtype == DType::F16) && weights[g.b.buf.index()] => {
                a + FACTORS
            }
            DType::F16 => {
                let each = if g.b.batch_stride > 0 { g.batch } else { 1 } * cols;
                let step = (WIDE / each).max(1).min(rows);
                (step * each).next_power_of_two().max(1 << 16)
            }
            _ if half == 0 => sliced,
            _ => f16(sliced) + a + FACTORS,
        }
    };
    // The most that is held, that a thin GEMM needs and that another needs.
    let [mut most, mut thins, mut others] = [0; 3];
    for (k, held) in p.kernels.iter().zip(held(p, weights, widen)) {
        let KernelBody::Gemm(g) = &k.body else {
            continue;
        };
        if gemv::fits(g) {
            continue;
        }
        if half_thin && thin(g, widen) {
            let a = f16(g.m * g.k) + THIN;
            most = most.max(a);
            thins = thins.max(a + f16(g.m * g.n) + f16(g.k * g.n));
        } else {
            others = others.max(floats(g, held));
        }
    }
    4 * thins.max(most + others) as u64
}

/// `p` as it runs: iotas folded, consecutive kernels that run one thread
/// per element over the same loops merged into one, small kernels grouped
/// and passes over the same elements joined. No kernel of the result runs
/// both before and after a value crosses to another card or from it. With a scale
/// of the loss none runs in two of the forward pass, the backward pass and the
/// updates: a gradient too large for f16 runs the step again, which a kernel that
/// wrote a part of a param or a sum of gradients does not allow.
fn prepare(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let mut p = iota::fold(p);
    let mut rest = std::mem::take(&mut p.kernels);
    let all = KernelProgram {
        kernels: rest.clone(),
        ..p.clone()
    };
    let mut cuts: Vec<usize> = all.crossings().iter().map(|c| c.at).collect();
    if scaled(&all) {
        cuts.extend(backward(&all));
        let persistent = |b: &frugl_sched::BufferId| all.buffer(*b).kind.is_persistent();
        cuts.extend((rest.iter()).position(|k| k.writes().iter().any(persistent)));
    }
    cuts.sort_unstable();
    let mut parts = Vec::new();
    for &at in cuts.iter().rev() {
        if at < rest.len() {
            parts.push(rest.split_off(at));
        }
    }
    parts.push(rest);
    for kernels in parts.into_iter().rev().filter(|k| !k.is_empty()) {
        let part = KernelProgram {
            kernels,
            ..p.clone()
        };
        p.kernels.extend(joined(&part, addr).kernels);
    }
    p
}

/// `p` with the kernels joined that [`prepare`] joins.
fn joined(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let merged = frugl_sched::merge(p, addr, |k| match &k.body {
        KernelBody::Loop(l) => launch(p, addr, l) == Launch::Elementwise,
        KernelBody::Gemm(_)
        | KernelBody::Conv(_)
        | KernelBody::Fetch(_)
        | KernelBody::Attention(_)
        | KernelBody::Masked(_) => false,
    });
    let mut p = group::group(&rows::rows(&merged, addr), addr);
    for i in 0..p.kernels.len() {
        if let KernelBody::Loop(l) = &p.kernels[i].body {
            let body = KernelBody::Loop(passes::passes(&p, addr, l));
            p.kernel_mut(i).body = body;
        }
    }
    p
}

/// Iterations of pass `i` of `l` per outer iteration.
fn inner(l: &LoopNest, i: usize) -> usize {
    l.passes[i].inner.iter().product()
}

/// How `l` runs.
fn launch(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> Launch {
    if l.ordered > 0 {
        return if l.parallel {
            Launch::Scan
        } else {
            Launch::Serial
        };
    }
    let rows: usize = l.outer.iter().product();
    if !p.splits(addr, l, false) {
        return if l.parallel && rows > 1 && scatters(p, addr, l) {
            Launch::Scatter
        } else if l.parallel && rows > 1 {
            Launch::Threads
        } else {
            Launch::Serial
        };
    }
    let widest = (0..l.passes.len()).map(|i| inner(l, i)).max().unwrap_or(1);
    let reduces = l.passes.iter().any(|pass| !pass.reductions.is_empty());
    if let [_] = &l.passes[..]
        && !reduces
    {
        return Launch::Elementwise;
    }
    // Passes without inner loops would leave all but one thread of a row
    // idle.
    if widest == 1 && !reduces {
        return Launch::Threads;
    }
    // So would short passes. One with a limit stays a row, which stops at it.
    let limited = l.passes.iter().any(|pass| pass.limit.is_some());
    if widest <= SHORT_ROW && rows > 1 && !limited {
        return Launch::Threads;
    }
    if columns(l) {
        return Launch::Rows {
            threads: COLUMN,
            lanes: WARP,
        };
    }
    Launch::Rows {
        threads: widest.next_power_of_two().clamp(MIN_ROW, BLOCK),
        lanes: 1,
    }
}

/// True if `l` is a scatter_add of many rows of `x` to rows of its result
/// at a runtime index, such as the gradient of a token table. One thread
/// for each column would add them one after another and wait for memory each
/// time: 1,024 tokens took 0.27 ms on a T4.
///
/// The last pass only adds to the result, at an index that is the same for
/// all columns, and loads nothing from it. A pass before it stores what each
/// row starts from.
fn scatters(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> bool {
    let outer = l.outer.len();
    let Some((last, first)) = l.passes.split_last() else {
        return false;
    };
    let [
        Store {
            access,
            accumulate: true,
            ..
        },
    ] = &last.stores[..]
    else {
        return false;
    };
    let Some(ix) = &access.index else {
        return false;
    };
    let loads = || {
        last.insts.iter().filter_map(|(r, i)| match i {
            Inst::Load(a) => Some((r, a)),
            _ => None,
        })
    };
    let starts = |pass: &Pass| {
        let row = |a: &Access| a.index.is_none() && a.strides.last() == Some(&ix.stride);
        pass.inner == [ix.bound]
            && pass.reductions.is_empty()
            && pass.stores.iter().all(|s| row(&s.access))
    };
    last.inner.iter().product::<usize>() >= PARTS
        && last.reductions.is_empty()
        && last.finite.is_empty()
        && p.buffer(access.buf).dtype == DType::F32
        && access.strides[outer..].iter().all(|&s| s == 0)
        && loads().all(|(_, a)| a.index.is_none() && !p.overlap(addr, a, access))
        && loads().any(|(r, a)| *r == ix.reg && a.strides[..outer].iter().all(|&s| s == 0))
        && first.iter().all(starts)
}

/// Whether step `p` has a scale of its loss.
fn scaled(p: &KernelProgram) -> bool {
    p.scalars.iter().any(|&b| p.buffer(b).name == SCALE)
}

/// The first kernel of the backward pass of `p`.
fn backward(p: &KernelProgram) -> Option<usize> {
    (p.kernels.iter()).position(|k| k.origin.phase == Phase::Backward)
}

/// The step status for a value of kernel `i` that f16 does not hold. From kernel
/// `again` on, the first of the backward pass, a step with a scale of the loss may run again with a
/// smaller one. The kernels there that compute forward values again count too, as
/// they can be joined with those of gradients.
fn error(again: Option<usize>, i: usize) -> &'static str {
    match again {
        Some(b) if b <= i => "FRUGL_ERR_GRAD",
        _ => "FRUGL_ERR_F16",
    }
}

/// True if `l` adds up the columns of matrices: its outer iterations next to
/// each other reduce elements next to each other. With a block for each
/// column, each thread would fetch 32 bytes of memory for the 4 it adds.
/// So the threads of a warp each take a column instead.
fn columns(l: &LoopNest) -> bool {
    let Some(last) = l.outer.len().checked_sub(1) else {
        return false;
    };
    let reducing = || l.passes.iter().filter(|pass| !pass.reductions.is_empty());
    let along = |a: &Access, s: isize| a.index.is_none() && a.strides[last] == s;
    l.outer[last].is_multiple_of(WARP)
        && l.passes.iter().all(|pass| pass.limit.is_none())
        && reducing().all(|pass| pass.accesses().all(|a| along(a, 0) || along(a, 1)))
        && reducing().all(|pass| pass.accesses().any(|a| along(a, 1)))
        && reducing().next().is_some()
}
