//! The text of GEMV kernels: GEMMs whose C has few rows, such as the
//! matrix-vector products and the attention over a KV cache of a model
//! that generates one token at a time.
//!
//! Such a GEMM is memory-bound: it reads all of B once and little else. So
//! its threads load the elements of B next to those of their neighbours,
//! several at a time where B is aligned for it, and every row of C keeps
//! its own sums, so B is read once for all of them. A GEMV follows the
//! limits of its GEMM, which stop it at the filled part of a KV cache.
//!
//! A transposed B may be q8 or q4 weights. A thread then loads the codes
//! of a whole block of [`QBLOCK`] values at once, adds its products with
//! A and multiplies the sum by the block's scale, so the weights are
//! never widened in memory.
//!
//! The text is the common subset of C99 and CUDA C++, as that of the loop
//! kernels (see `kernel.rs`), and the threads of a block meet in shared
//! memory after a wait. Each element of C adds its products in an order
//! that depends only on the GEMM, so every run gives the same bits.

use crate::fuse::stored;
use crate::kernel::{self, GUARD, Kernel, Tail};
use crate::{BLOCK, MAX_GRID};
use frugl_codegen_c::CgError;
use frugl_codegen_c::expr::literal;
use frugl_ir::{DType, QBLOCK};
use frugl_sched::{Gemm, KernelProgram, Limit, LoopNest, Matrix, Pick};
use std::fmt::Write;

/// Most rows of C that a GEMV computes. A GEMM with more runs in cuBLAS.
pub const ROWS: usize = 8;

/// The fewest values of a matrix that a GEMM picks from a table for which
/// it is unpacked once for all rows that picked it (see [`sorts`]).
const SORTED: usize = 1 << 17;

/// Partial sums that one thread adds up in each of the two steps that
/// combine the sums of the threads of a column.
const FOLD: usize = 16;

/// Most threads of a block that split k for one column of C with B as
/// stored, so that the one thread that adds their sums has few to add.
const SLICES: usize = 16;

/// A k from which a GEMV with B as stored has many rows of B to read, as
/// an attention over a long KV cache has.
const LONG: usize = 2048;

/// Most threads of a block that split a k of at least [`LONG`] for one
/// column of C, in blocks of up to [`LONG_BLOCK`] threads. The values of
/// 8 heads of Qwen3-0.6B are 128 columns: 32 blocks. With 8 threads for a
/// column they kept 8192 loads in flight and read a cache of 8000 tokens at
/// under half the speed of a T4's memory.
const LONG_SLICES: usize = 32;

/// Most threads of a block of such a GEMV: as many as a block may have. The
/// compiler has to leave registers for all of them (see `FRUGL_CUDA_LONG`):
/// one for 4 rows of C took 66 each, and a T4 started at most 896 threads.
const LONG_BLOCK: usize = 1024;

/// Most columns of C that a block takes with B as stored.
const COLS: usize = 32;

/// Most chunks of a row of a transposed B that one thread adds up for a
/// column of C, instead of a lane for each chunk.
const ALONE: usize = 32;

/// Most lanes of a column of C with several rows whose lanes take one
/// column each, so that a lane loads more of B for its loads of A and
/// there are fewer sums to add up. On a Tesla T4 a GEMV of 8 rows, k 1024
/// and n 3072 in f16 took 279 us with 128 lanes a column, 157 with the
/// sums of a lane on different banks and 71 with 64 lanes as well. One
/// row takes 41. 8 to 32 lanes were no faster for the matrices of
/// Qwen3-0.6B, and 4 were faster for some and slower for others.
const ROW_LANES: usize = 64;

/// The fewest blocks of a GEMV whose lanes share the loads of A between
/// columns of C, so that it still spreads over the GPU.
const MIN_GRID: usize = 32;

/// A GEMV of fewer blocks than this gives a block one column of C, so
/// that more of them run at once. Mid-size matrices ran at half the speed
/// of the GPU's memory with fewer, larger blocks.
const GRID: usize = 256;

/// The start of the line that declares the sums of the lanes of a block.
const SUMS: &str = "    FRUGL_SHARED float pf_[";

/// True if `g` runs in cuBLAS with its rows sorted by the matrix of B that
/// their batch picks: there are more than [`ROWS`] in all for each matrix of
/// the table, so a GEMV would read most matrices many times. The rows
/// of A and of C have to be the same distance apart in a batch and between
/// batches.
pub fn sorts(g: &Gemm) -> bool {
    let even = |m: &Matrix| g.m == 1 || g.batch == 1 || m.batch_stride == g.m * m.ld;
    let many = |i: &Pick| g.batch * g.m > ROWS * i.among && g.n * g.k >= SORTED;
    g.pick.as_ref().is_some_and(|i| many(i) || g.m > ROWS)
        && !g.ta
        && g.beta == 0.0
        && [g.n, g.k]
            .iter()
            .all(|d| g.batch * g.m * d <= u32::MAX as usize)
        && even(&g.a)
        && even(&g.c)
        && g.limits().next().is_none()
}

/// True if `g` runs as a GEMV. One with a quantized B does if B is
/// transposed, so that its blocks run along k, or if it picks its B from
/// a table, which cuBLAS cannot read: the backward pass of a mixture of
/// experts reads the picked matrices as stored.
pub fn fits(g: &Gemm) -> bool {
    let outs = g.batch.checked_mul(g.n);
    let b = match g.b.dtype {
        DType::F32 | DType::BF16 | DType::F16 => true,
        d if d.is_quantized() => {
            let blocks = |d: &[usize]| d.iter().all(|d| d.is_multiple_of(QBLOCK));
            blocks(&[g.b.ld, g.b.offset, g.b.batch_stride])
                && match g.tb {
                    true => blocks(&[g.k]),
                    false => g.pick.is_some(),
                }
        }
        _ => false,
    };
    g.m <= ROWS
        && !sorts(g)
        && g.factors.is_none()
        && b
        && outs.is_some_and(|o| o <= u32::MAX as usize)
        && [g.k, g.a.ld, g.b.ld, g.c.ld]
            .iter()
            .all(|&d| d <= i32::MAX as usize)
}

/// The byte offset in the arena of the first element of `m`, or of its
/// code if it is quantized.
fn at(addr: &[u64], m: &Matrix) -> u64 {
    let bytes = match m.dtype {
        d if d.is_quantized() => d.code_bytes(m.offset),
        d => (m.offset * d.size()) as u64,
    };
    addr[m.buf.index()] + bytes
}

/// True if every row of `m`, of rows `ld` elements apart, starts at a
/// multiple of 16 bytes in the arena, which starts at one itself.
fn aligned(addr: &[u64], m: &Matrix) -> bool {
    let per = 16 / m.dtype.size();
    at(addr, m).is_multiple_of(16) && m.ld.is_multiple_of(per) && m.batch_stride.is_multiple_of(per)
}

/// Declares the pointer `name` to the first element of `m` in the batch
/// that `batch` names, if any: `p_`, or `x_` for the matrix of B that the
/// batch picks. A quantized `m` points to its codes, and `{name}s` to the
/// scales of its blocks, from offset 3.
fn operand(w: &mut String, o: usize, name: &str, m: &Matrix, written: bool, batch: Option<&str>) {
    let ty = match m.dtype {
        DType::BF16 | DType::F16 => "uint16_t",
        d if d.is_quantized() => "uint8_t",
        _ => "float",
    };
    let q = if written { "" } else { "const " };
    let shift = |s: u64| match (batch, s) {
        (None, _) | (_, 0) => String::new(),
        (Some(p), s) => format!(" + (long){p} * {s}"),
    };
    let (step, scales) = match m.dtype {
        d if d.is_quantized() => (d.code_bytes(m.batch_stride), m.batch_stride / QBLOCK),
        _ => (m.batch_stride as u64, 0),
    };
    writeln!(
        w,
        "    {q}{ty} *{name} = ({q}{ty} *)(A_ + o{o}){};",
        shift(step)
    )
    .unwrap();
    if m.dtype.is_quantized() {
        writeln!(
            w,
            "    const uint16_t *{name}s = (const uint16_t *)(A_ + o3){};",
            shift(scales as u64)
        )
        .unwrap();
    }
}

/// Declares the three operands of `g` for batch `p_` of several if
/// `batches`. With a pick it first declares `x_`, the matrix of B that
/// the batch picks, read through the next pointer argument, whose offset
/// it adds to `offsets`. A bad index sets the step status and picks
/// matrix 0. Threads past the last batch read the index of the first.
fn operands(w: &mut String, offsets: &mut Vec<i64>, addr: &[u64], g: &Gemm, batches: bool) {
    let p = batches.then_some("p_");
    let b = match &g.pick {
        None => p,
        Some(i) => {
            let o = offsets.len();
            let at = match batches {
                true => format!("p_ < {}u ? (long)p_ * {} : 0", g.batch, i.stride),
                false => "0".to_string(),
            };
            writeln!(
                w,
                "    unsigned x_ = (unsigned)frugl_index((int *)A_, ((const int32_t *)(A_ + o{o}))[{at}], {});",
                i.bound
            )
            .unwrap();
            offsets.push(addr[i.buf.index()] as i64 + 4 * i.offset as i64);
            Some("x_")
        }
    };
    operand(w, 0, "a", &g.a, false, p);
    operand(w, 1, "b", &g.b, false, b);
    operand(w, 2, "c", &g.c, true, p);
}

/// Declares `name`, the iterations that limit `l` leaves of `n`, read
/// through the next pointer argument, whose offset it adds to `offsets`.
fn limit(w: &mut String, offsets: &mut Vec<i64>, addr: &[u64], name: &str, n: usize, l: &Limit) {
    let o = offsets.len();
    writeln!(
        w,
        "    unsigned {name} = (unsigned)frugl_limit(*(const int32_t *)(A_ + o{o}), {n});"
    )
    .unwrap();
    offsets.push(addr[l.buf.index()] as i64 + 4 * l.offset as i64);
}

/// The value of C after the GEMM at `at`, from the sum `v` of products.
fn out(g: &Gemm, at: &str, v: &str) -> String {
    let f32 = |v: f32| literal(v as f64, DType::F32);
    let mut v = v.to_string();
    if g.alpha != 1.0 {
        v = format!("{} * {v}", f32(g.alpha));
    }
    if g.beta != 0.0 {
        v = format!("{} * {at} + {v}", f32(g.beta));
    }
    v
}

/// Element `l` of row `i` of op(A).
fn x(g: &Gemm, i: usize, l: &str) -> String {
    let lda = g.a.ld;
    if g.ta {
        format!("a[(long)({l}) * {lda} + {i}]")
    } else {
        format!("a[{} + {l}]", i * lda)
    }
}

/// Element `e` of B as f32. One of a quantized B is its code times the
/// scale of its block.
fn y(g: &Gemm, e: &str) -> String {
    match g.b.dtype {
        DType::BF16 => format!("frugl_bf16_load(b[{e}])"),
        DType::F16 => format!("frugl_cuda_f16(b[{e}])"),
        DType::Q8 => format!("frugl_q8_at(b, bs, {e})"),
        DType::Q4 => format!("frugl_q4_at(b, bs, {e})"),
        _ => format!("b[{e}]"),
    }
}

/// The eight values in f32 of a bf16 or f16 B that `frugl_load_u4` loaded
/// to `v`.
fn halves(g: &Gemm, v: &str) -> Vec<String> {
    ["x", "y", "z", "w"]
        .iter()
        .flat_map(|c| match g.b.dtype {
            DType::F16 => [
                format!("frugl_cuda_f16((uint16_t)({v}.{c} & 0xffffu))"),
                format!("frugl_cuda_f16((uint16_t)({v}.{c} >> 16))"),
            ],
            _ => [
                format!("frugl_float({v}.{c} << 16)"),
                format!("frugl_float({v}.{c} & 0xffff0000u)"),
            ],
        })
        .collect()
}

/// `terms` added in pairs: (t0 + t1) + (t2 + t3) and so on.
fn pairwise(terms: &[String]) -> String {
    match terms {
        [t] => t.clone(),
        _ => {
            let (lo, hi) = terms.split_at(terms.len() / 2);
            let side = |t: &[String]| match t {
                [t] => t.clone(),
                _ => format!("({})", pairwise(t)),
            };
            format!("{} + {}", side(lo), side(hi))
        }
    }
}

/// True if `g` is a GEMV that can share a launch with others: its blocks have
/// at most [`BLOCK`] threads.
pub fn beside(g: &Gemm) -> bool {
    fits(g) && (g.tb || g.k < LONG)
}

/// The line that stores `v` in element `j` of row `i` of C, or of the row of
/// the batch `p_`, if `when` holds, and what `tail` does with it.
fn put(
    w: &mut String,
    g: &Gemm,
    tail: Option<&Tail>,
    pad: &str,
    when: &str,
    (i, j): (usize, &str),
    v: &str,
) {
    let at = format!("c[{} + {j}]", i * g.c.ld);
    let v = out(g, &at, v);
    let Some(tail) = tail else {
        writeln!(w, "{pad}{when}{at} = {v};").unwrap();
        return;
    };
    writeln!(w, "{pad}{when}{{").unwrap();
    writeln!(w, "{pad}    float v_ = {v};").unwrap();
    let batch = match g.batch {
        1 => String::new(),
        _ => format!("p_ * {}u + ", g.m * g.n),
    };
    writeln!(w, "{pad}    unsigned e_ = {batch}{}u + {j};", i * g.n).unwrap();
    for line in tail.text.lines() {
        writeln!(w, "{pad}    {line}").unwrap();
    }
    writeln!(w, "{pad}}}").unwrap();
}

/// The function that runs `gemvs` at the same time, each in blocks of its
/// own and with the loops of its tail, and its launch.
pub fn kernels(
    p: &KernelProgram,
    addr: &[u64],
    gemvs: &[(&Gemm, Vec<&LoopNest>)],
    guard: bool,
) -> Result<Kernel, CgError> {
    let mut parts = Vec::new();
    for (g, tail) in gemvs {
        parts.push(kernel(p, addr, g, tail, guard && gemvs.len() == 1)?);
    }
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    let block = parts.iter().map(|k| k.block).max().unwrap_or(1);
    let (mut args, mut w, mut offsets, mut grid) = (String::new(), String::new(), Vec::new(), 0);
    let mut sums = 0;
    for (i, k) in parts.iter().enumerate() {
        // The names of the arguments in the text of the part.
        let (head, body) = k.text.split_once("\n{\n").expect("a kernel has a body");
        let names = head.trim_matches(['(', ')']).split(", ").skip(1);
        let other = if i > 0 { "else " } else { "" };
        writeln!(w, "    {other}if (blockIdx.x < {}u) {{", grid + k.grid).unwrap();
        writeln!(w, "    unsigned g_ = blockIdx.x - {grid}u;").unwrap();
        for name in names {
            let name = name.strip_prefix("long ").expect("an offset is a long");
            write!(args, ", long a{}", offsets.len()).unwrap();
            writeln!(w, "    long {name} = a{};", offsets.len()).unwrap();
            offsets.push(0);
        }
        // A block runs one part, so the parts share the memory for sums.
        let body = match body.split_once(SUMS) {
            None => body.to_string(),
            Some((before, rest)) => {
                let (n, after) = rest.split_once("];\n").expect("a length ends the line");
                sums = sums.max(n.parse::<usize>().expect("a length is a number"));
                format!("{before}{after}")
            }
        };
        // Threads past the block of the part have no work.
        let body = body.replace("blockIdx.x", "g_");
        let body = match k.block == block {
            true => body,
            false => body.replace(
                "int live_ = ",
                &format!("int live_ = threadIdx.x < {}u && ", k.block),
            ),
        };
        w.push_str(body.strip_suffix("}\n").expect("a body ends with a brace"));
        writeln!(w, "    }}").unwrap();
        grid += k.grid;
    }
    if grid > MAX_GRID {
        return Err(CgError(
            "GEMVs have too many columns for one CUDA launch".into(),
        ));
    }
    if sums > 0 {
        w.insert_str(0, &format!("{SUMS}{sums}];\n"));
    }
    Ok(Kernel {
        text: format!("(uint8_t *A_{args})\n{{\n{w}}}\n"),
        offsets: parts.iter().flat_map(|k| k.offsets.clone()).collect(),
        grid,
        block,
        phases: parts.iter().map(|k| k.phases).max().unwrap_or(1),
    })
}

/// The function that runs `g`, with the loops `tail` over the elements of its
/// C, and its launch. With `guard` it first reads the step status and does
/// nothing after a failure.
fn kernel(
    p: &KernelProgram,
    addr: &[u64],
    g: &Gemm,
    tail: &[&LoopNest],
    guard: bool,
) -> Result<Kernel, CgError> {
    let tail = (tail.first()).map(|l| {
        let c = stored(g, &l.outer).expect("a tail walks a C without gaps");
        kernel::tail(p, addr, c, tail)
    });
    let tail = tail.as_ref();
    let mut offsets: Vec<i64> = [&g.a, &g.b, &g.c]
        .iter()
        .map(|m| at(addr, m) as i64)
        .collect();
    // The scale of the block of B's first element.
    let q = g.b.dtype;
    if q.is_quantized() {
        let scales = addr[g.b.buf.index()] + q.code_bytes(p.buffer(g.b.buf).elems);
        offsets.push((scales + 2 * (g.b.offset / QBLOCK) as u64) as i64);
    }
    let mut w = String::new();
    let (blocks, block, phases) = if g.tb {
        along_rows(&mut w, addr, g, tail, &mut offsets)
    } else {
        along_columns(&mut w, addr, g, tail, &mut offsets)
    };
    let mut args: String = (0..offsets.len()).map(|k| format!(", long o{k}")).collect();
    if let Some(tail) = tail {
        args.extend((0..tail.offsets.len()).map(|k| format!(", long q{k}")));
        offsets.extend(&tail.offsets);
    }
    let guard = if guard { GUARD } else { "" };
    let text = format!("(uint8_t *A_{args})\n{{\n{guard}{w}}}\n");
    if blocks > MAX_GRID {
        return Err(CgError(format!(
            "a GEMM of {} x {}x{}x{} has too many columns for one CUDA launch",
            g.batch, g.m, g.n, g.k
        )));
    }
    Ok(Kernel {
        text,
        offsets,
        grid: blocks.max(1),
        block,
        phases,
    })
}

/// Elements of a row of B that a thread loads at once, if the rows of B
/// are aligned for it.
fn vector(addr: &[u64], g: &Gemm) -> usize {
    match g.b.dtype {
        _ if !aligned(addr, &g.b) => 1,
        DType::BF16 | DType::F16 => 8,
        _ => 4,
    }
}

/// The GEMV with a transposed B, whose rows run along k. `lanes` threads
/// take each column of C and split its row of B in chunks of
/// [`vector`] elements: lane `l` takes chunks `l`, `l + lanes`, ... in
/// order, with a sum for each element of a chunk and each row of C. A
/// lane adds its sums in pairs, the first lane of every [`FOLD`] adds
/// theirs in order and the first lane of the column adds those in order.
/// The lanes of a quantized B split its blocks instead, and may take
/// several columns of C at once (see [`block_sums`] and [`shared`]). One
/// thread takes a column whose row of B is short (see [`alone`]).
/// Returns the blocks, the threads of a block and the phases.
fn along_rows(
    w: &mut String,
    addr: &[u64],
    g: &Gemm,
    tail: Option<&Tail>,
    offsets: &mut Vec<i64>,
) -> (usize, usize, usize) {
    let (k, n, m) = (g.k, g.n, g.m);
    let outs = g.batch * n;
    // A quantized B is read by blocks, without chunks. Its lanes take
    // `share` columns of C, `u_` and those after it, with one sum for
    // each and each row of C.
    let quantized = g.b.dtype.is_quantized();
    let vec = if quantized { 1 } else { vector(addr, g) };
    let chunks = if quantized { 0 } else { k / vec };
    let lanes = match quantized {
        true => lanes(k / QBLOCK),
        false => lanes(chunks.max(k % vec)),
    };
    if !quantized && (2..=ALONE).contains(&chunks) && chunks == lanes && k.is_multiple_of(vec) {
        return alone(w, addr, g, tail, offsets, vec);
    }
    let share = if quantized { shared(g, lanes) } else { 1 };
    // Rows of C whose lanes take one column each (see [`ROW_LANES`]).
    let lanes = match share {
        1 if m > 1 => lanes.min(ROW_LANES),
        _ => lanes,
    };
    // Groups of lanes of a block.
    let mut cols = (BLOCK / lanes).min(outs.div_ceil(share).next_power_of_two());
    while cols > 1 && outs.div_ceil(cols * share) < GRID {
        cols /= 2;
    }
    let block = cols * lanes;
    // The sums of a lane for each row and column of C lie `stride` apart.
    // With several, one more than a block keeps the lanes that add them up
    // on different banks of shared memory.
    let stride = if m * share > 1 { block + 1 } else { block };
    if lanes > 1 {
        writeln!(w, "{SUMS}{}];", m * share * stride).unwrap();
    }
    let first = match share {
        1 => format!("blockIdx.x * {cols}u + t_ / {lanes}u"),
        _ => format!("(blockIdx.x * {cols}u + t_ / {lanes}u) * {share}u"),
    };
    writeln!(
        w,
        "    unsigned t_ = threadIdx.x, u_ = {first}, l_ = t_ % {lanes}u;"
    )
    .unwrap();
    // Threads past the last column have no work, but wait with the others.
    writeln!(w, "    int live_ = u_ < {outs}u;").unwrap();
    let batches = g.batch > 1;
    if batches {
        writeln!(w, "    unsigned p_ = u_ / {n}u, j_ = u_ % {n}u;").unwrap();
    } else {
        writeln!(w, "    unsigned j_ = u_;").unwrap();
    }
    if let Some(l) = &g.n_limit {
        limit(w, offsets, addr, "n_", n, l);
        writeln!(w, "    live_ = live_ && j_ < n_;").unwrap();
    }
    // Whether each column after the first is one of C.
    for c in 1..share {
        writeln!(w, "    int live{c}_ = u_ + {c}u < {outs}u;").unwrap();
    }
    operands(w, offsets, addr, g, batches);
    if quantized {
        let (codes, scales) = (g.b.dtype.code_bytes(g.b.ld), g.b.ld / QBLOCK);
        writeln!(
            w,
            "    b += (long)j_ * {codes};\n    bs += (long)j_ * {scales};"
        )
        .unwrap();
    } else {
        writeln!(w, "    b += (long)j_ * {};", g.b.ld).unwrap();
    }
    writeln!(w, "    FRUGL_PHASE(0) {{").unwrap();
    writeln!(w, "        if (live_) {{").unwrap();
    let pad = "            ";
    // The sums of a lane for each row of C: one for each element of a
    // chunk, or for each column with a quantized B.
    let sums = if quantized { share } else { vec };
    for i in 0..m {
        let s: Vec<String> = (0..sums).map(|e| format!("s{i}_{e} = 0.0f")).collect();
        writeln!(w, "{pad}float {};", s.join(", ")).unwrap();
    }
    if quantized {
        block_sums(w, addr, g, lanes, share, pad);
    }
    // A may be loaded four elements at a time if its rows are aligned
    // and run along k.
    let a4 = vec >= 4 && !g.ta && aligned(addr, &g.a);
    if chunks > 0 {
        writeln!(
            w,
            "{pad}for (unsigned q = l_ * {vec}u; q < {}u; q += {}u) {{",
            chunks * vec,
            lanes * vec
        )
        .unwrap();
        let ys: Vec<String> = match vec {
            8 => {
                writeln!(w, "{pad}    frugl_u4 y = frugl_load_u4(b + q);").unwrap();
                halves(g, "y")
            }
            4 => {
                writeln!(w, "{pad}    frugl_f4 y = frugl_load_f4(b + q);").unwrap();
                ["x", "y", "z", "w"]
                    .iter()
                    .map(|c| format!("y.{c}"))
                    .collect()
            }
            _ => vec![y(g, "q")],
        };
        for i in 0..m {
            let xs: Vec<String> = if a4 {
                for h in 0..vec / 4 {
                    writeln!(
                        w,
                        "{pad}    frugl_f4 x{i}_{h} = frugl_load_f4(a + {} + q);",
                        i * g.a.ld + 4 * h
                    )
                    .unwrap();
                }
                (0..vec)
                    .map(|e| format!("x{i}_{}.{}", e / 4, ["x", "y", "z", "w"][e % 4]))
                    .collect()
            } else {
                (0..vec).map(|e| x(g, i, &format!("q + {e}"))).collect()
            };
            for (e, (xv, yv)) in xs.iter().zip(&ys).enumerate() {
                writeln!(w, "{pad}    s{i}_{e} = s{i}_{e} + {xv} * {yv};").unwrap();
            }
        }
        writeln!(w, "{pad}}}").unwrap();
    }
    if !k.is_multiple_of(vec) {
        writeln!(
            w,
            "{pad}for (unsigned q = {}u + l_; q < {k}u; q += {lanes}u) {{",
            chunks * vec
        )
        .unwrap();
        writeln!(w, "{pad}    float y = {};", y(g, "q")).unwrap();
        for i in 0..m {
            writeln!(w, "{pad}    s{i}_0 = s{i}_0 + {} * y;", x(g, i, "q")).unwrap();
        }
        writeln!(w, "{pad}}}").unwrap();
    }
    // What a group of lanes adds up and stores: a lane's sum, its
    // element of C and what the store waits for, if anything.
    let mut slots: Vec<(String, usize, String, Option<String>)> = Vec::new();
    for i in 0..m {
        let s: Vec<String> = (0..sums).map(|e| format!("s{i}_{e}")).collect();
        if !quantized {
            slots.push((pairwise(&s), i, "j_".into(), None));
            continue;
        }
        for (c, s) in s.into_iter().enumerate() {
            let j = if c > 0 {
                format!("{c} + j_")
            } else {
                "j_".into()
            };
            slots.push((s, i, j, (c > 0).then(|| format!("if (live{c}_) "))));
        }
    }
    let when = |live: &Option<String>| live.clone().unwrap_or_default();
    for (o, (v, i, j, live)) in slots.iter().enumerate() {
        if lanes > 1 {
            writeln!(w, "{pad}pf_[{} + t_] = {v};", o * stride).unwrap();
        } else {
            put(w, g, tail, pad, &when(live), (*i, j), &format!("({v})"));
        }
    }
    writeln!(w, "        }}\n    }}").unwrap();
    if lanes == 1 {
        return (outs.div_ceil(cols * share), block, 1);
    }
    let mut phase = 0;
    let mut wait = |w: &mut String| {
        phase += 1;
        writeln!(w, "    FRUGL_SYNC;\n    FRUGL_PHASE({phase}) {{").unwrap();
    };
    // The sums left for the first lane of a column and how far apart.
    let (mut left, mut step) = (lanes, 1);
    // Each of the first lanes adds one sum of the block, if they are enough.
    let spread = slots.len() <= lanes.min(FOLD);
    if lanes > FOLD {
        wait(w);
        if spread {
            let some = slots.len();
            writeln!(w, "        if (live_ && l_ % {FOLD}u < {some}u) {{").unwrap();
            writeln!(
                w,
                "            unsigned o_ = l_ % {FOLD}u, at_ = o_ * {stride}u + t_ - o_;"
            )
            .unwrap();
            writeln!(w, "            float v = pf_[at_];").unwrap();
            writeln!(w, "            for (unsigned q = 1; q < {FOLD}u; q++)").unwrap();
            writeln!(w, "                v = v + pf_[at_ + q];").unwrap();
            writeln!(w, "            pf_[at_] = v;").unwrap();
        } else {
            writeln!(w, "        if (live_ && l_ % {FOLD}u == 0) {{").unwrap();
            for o in 0..slots.len() {
                writeln!(w, "            float v{o} = pf_[{} + t_];", o * stride).unwrap();
            }
            writeln!(w, "            for (unsigned q = 1; q < {FOLD}u; q++) {{").unwrap();
            for o in 0..slots.len() {
                writeln!(
                    w,
                    "                v{o} = v{o} + pf_[{} + t_ + q];",
                    o * stride
                )
                .unwrap();
            }
            writeln!(w, "            }}").unwrap();
            for o in 0..slots.len() {
                writeln!(w, "            pf_[{} + t_] = v{o};", o * stride).unwrap();
            }
        }
        writeln!(w, "        }}\n    }}").unwrap();
        (left, step) = (lanes / FOLD, FOLD);
    }
    wait(w);
    if spread {
        writeln!(w, "        if (live_ && l_ < {}u) {{", slots.len()).unwrap();
        writeln!(w, "            unsigned at_ = l_ * {stride}u + t_ - l_;").unwrap();
        writeln!(w, "            float v = pf_[at_];").unwrap();
        writeln!(w, "            for (unsigned q = 1; q < {left}u; q++)").unwrap();
        writeln!(w, "                v = v + pf_[at_ + q * {step}u];").unwrap();
        for (o, (_, i, j, live)) in slots.iter().enumerate() {
            let live = match live {
                Some(_) => format!(" && live{}_", o % share),
                None => String::new(),
            };
            let when = format!("if (l_ == {o}u{live}) ");
            put(w, g, tail, pad, &when, (*i, j), "v");
        }
    } else {
        writeln!(w, "        if (live_ && l_ == 0) {{").unwrap();
        for o in 0..slots.len() {
            writeln!(w, "            float v{o} = pf_[{} + t_];", o * stride).unwrap();
        }
        writeln!(w, "            for (unsigned q = 1; q < {left}u; q++) {{").unwrap();
        for o in 0..slots.len() {
            let at = o * stride;
            writeln!(
                w,
                "                v{o} = v{o} + pf_[{at} + t_ + q * {step}u];"
            )
            .unwrap();
        }
        writeln!(w, "            }}").unwrap();
        for (o, (_, i, j, live)) in slots.iter().enumerate() {
            put(w, g, tail, pad, &when(live), (*i, j), &format!("v{o}"));
        }
    }
    writeln!(w, "        }}\n    }}").unwrap();
    (outs.div_ceil(cols * share), block, phase + 1)
}

/// The GEMV with a transposed B of short rows, at most [`ALONE`] chunks
/// that are as many as [`along_rows`] would give lanes: one thread takes a
/// column of C and adds the products of each chunk and then the chunks,
/// in the order in which the lanes would, so C gets the same bits. The
/// scores of attention over a KV cache are such a GEMV, with half a head
/// in a row and the context in columns. Most of its columns are past the
/// position, and a thread of one of those ends at once, where a block of
/// lanes would start and wait for each other.
fn alone(
    w: &mut String,
    addr: &[u64],
    g: &Gemm,
    tail: Option<&Tail>,
    offsets: &mut Vec<i64>,
    vec: usize,
) -> (usize, usize, usize) {
    const WORD: [&str; 4] = ["x", "y", "z", "w"];
    let (n, m) = (g.n, g.m);
    let (outs, chunks) = (g.batch * n, g.k / vec);
    writeln!(w, "    unsigned u_ = blockIdx.x * {BLOCK}u + threadIdx.x;").unwrap();
    writeln!(w, "    int live_ = u_ < {outs}u;").unwrap();
    let batches = g.batch > 1;
    if batches {
        writeln!(w, "    unsigned p_ = u_ / {n}u, j_ = u_ % {n}u;").unwrap();
    } else {
        writeln!(w, "    unsigned j_ = u_;").unwrap();
    }
    if let Some(l) = &g.n_limit {
        limit(w, offsets, addr, "n_", n, l);
        writeln!(w, "    live_ = live_ && j_ < n_;").unwrap();
    }
    operands(w, offsets, addr, g, batches);
    writeln!(w, "    b += (long)j_ * {};", g.b.ld).unwrap();
    writeln!(w, "    FRUGL_PHASE(0) {{").unwrap();
    writeln!(w, "        if (live_) {{").unwrap();
    let pad = "            ";
    let a4 = vec >= 4 && !g.ta && aligned(addr, &g.a);
    for q in 0..chunks {
        let at = q * vec;
        let ys: Vec<String> = match vec {
            8 => {
                writeln!(w, "{pad}frugl_u4 y{q} = frugl_load_u4(b + {at});").unwrap();
                halves(g, &format!("y{q}"))
            }
            4 => {
                writeln!(w, "{pad}frugl_f4 y{q} = frugl_load_f4(b + {at});").unwrap();
                WORD.iter().map(|c| format!("y{q}.{c}")).collect()
            }
            _ => vec![y(g, &at.to_string())],
        };
        for i in 0..m {
            let xs: Vec<String> = if a4 {
                for h in 0..vec / 4 {
                    writeln!(
                        w,
                        "{pad}frugl_f4 x{i}_{q}_{h} = frugl_load_f4(a + {});",
                        i * g.a.ld + at + 4 * h
                    )
                    .unwrap();
                }
                (0..vec)
                    .map(|e| format!("x{i}_{q}_{}.{}", e / 4, WORD[e % 4]))
                    .collect()
            } else {
                (0..vec).map(|e| x(g, i, &(at + e).to_string())).collect()
            };
            // A lane starts each sum at zero.
            let terms: Vec<String> = (xs.iter().zip(&ys))
                .map(|(xv, yv)| format!("0.0f + {xv} * {yv}"))
                .collect();
            let terms: Vec<String> = match &terms[..] {
                [t] => vec![t.clone()],
                _ => terms.iter().map(|t| format!("({t})")).collect(),
            };
            writeln!(w, "{pad}float s{i}_{q} = {};", pairwise(&terms)).unwrap();
        }
    }
    for i in 0..m {
        // The first lane of every FOLD adds theirs in order, and the
        // first lane of the column adds those in order.
        let (left, step) = match chunks > FOLD {
            true => (chunks / FOLD, FOLD),
            false => (chunks, 1),
        };
        for f in (0..chunks).step_by(step).filter(|_| step > 1) {
            for q in 1..step {
                writeln!(w, "{pad}s{i}_{f} = s{i}_{f} + s{i}_{};", f + q).unwrap();
            }
        }
        writeln!(w, "{pad}float v{i} = s{i}_0;").unwrap();
        for q in 1..left {
            writeln!(w, "{pad}v{i} = v{i} + s{i}_{};", q * step).unwrap();
        }
        put(w, g, tail, pad, "", (i, "j_"), &format!("v{i}"));
    }
    writeln!(w, "        }}\n    }}").unwrap();
    (outs.div_ceil(BLOCK), BLOCK, 1)
}

/// Columns of C that a group of lanes takes with a quantized B. A lane
/// then loads the elements of A for a block once and multiplies them with
/// the codes of that block in the row of B of each column, so most of
/// what it loads is B. On a Tesla T4 that runs about 2.7 times as fast as
/// one column per group. The elements of A for a block stay in registers,
/// so only a C of one row or two shares them, and a small GEMM keeps
/// [`MIN_GRID`] blocks or more. The columns of a group are of one batch,
/// since another batch has another A and may have another B, so with
/// batches the group's size divides n. A limit along n, which no weights have, is
/// checked for one column.
fn shared(g: &Gemm, lanes: usize) -> usize {
    if g.m > 2 || g.n_limit.is_some() {
        return 1;
    }
    let outs = g.batch * g.n;
    let mut share = ROWS / g.m;
    while share > 1
        && (g.batch > 1 && !g.n.is_multiple_of(share)
            || (outs * lanes).div_ceil(BLOCK * share) < MIN_GRID)
    {
        share /= 2;
    }
    share
}

/// The loop of a lane over its blocks of a transposed B in q8 or q4: lane
/// `l` takes blocks `l`, `l + lanes`, ... of the rows of B of its `share`
/// columns in order. It first loads the codes and the scale of the block
/// of every column, each block's codes at once, and then the block of A.
/// Then for each column it adds the products of the codes and A in pairs
/// and adds that sum times the block's scale to the lane's sum for the
/// column and the row of C. With the loads first a lane waits for memory
/// once for a block of all its columns, and not once for each column,
/// which on a Tesla T4 takes 12 to 25% off a product with rows of up to
/// 4096 values. B comes from memory and A, which every block reads, from
/// the cache, so B is loaded first: with A first q8 decode of Qwen3-0.6B
/// on a T4 takes 9% longer. The codes of a block start at a multiple of
/// 16 bytes, since a buffer starts at one of [`frugl_sched::ALIGN`] and a
/// block has 16 bytes of codes in q4 and 32 in q8. A q4 block keeps code
/// `r` in the low half of byte `r` and code `r + 16` in the high half.
fn block_sums(w: &mut String, addr: &[u64], g: &Gemm, lanes: usize, share: usize, pad: &str) {
    const WORD: [&str; 4] = ["x", "y", "z", "w"];
    let nb = g.k / QBLOCK;
    writeln!(w, "{pad}for (unsigned q = l_; q < {nb}u; q += {lanes}u) {{").unwrap();
    // The codes of a block, in 16 bytes of q4 or 32 of q8, and byte `r` of
    // them shifted down to bit `bit` of it.
    let bytes = g.b.dtype.code_bytes(QBLOCK) as usize;
    let byte =
        |r: usize, bit: usize| format!("y{}.{} >> {}", r / 16, WORD[r / 4 % 4], 8 * (r % 4) + bit);
    let (codes, scales) = (g.b.dtype.code_bytes(g.b.ld), g.b.ld / QBLOCK);
    // A column past the last one of C loads what the first one does, so
    // that no load depends on a branch.
    let past = |c: usize, at: u64| match c {
        0 => "0".to_string(),
        _ => format!("(live{c}_ ? {at} : 0)"),
    };
    for c in 0..share {
        writeln!(
            w,
            "{pad}    uint16_t e{c} = bs[q + {}];",
            past(c, (c * scales) as u64)
        )
        .unwrap();
        for h in 0..bytes / 16 {
            writeln!(
                w,
                "{pad}    frugl_u4 y{c}_{h} = frugl_load_u4((const uint16_t *)(b + q * {bytes}u + {} + {}));",
                past(c, c as u64 * codes),
                16 * h
            )
            .unwrap();
        }
    }
    // A may be loaded four elements at a time if its rows are aligned
    // and run along k.
    let a4 = !g.ta && aligned(addr, &g.a);
    for i in (0..g.m).filter(|_| a4) {
        for h in 0..QBLOCK / 4 {
            writeln!(
                w,
                "{pad}    frugl_f4 x{i}_{h} = frugl_load_f4(a + {} + q * {QBLOCK}u);",
                i * g.a.ld + 4 * h
            )
            .unwrap();
        }
    }
    for c in 0..share {
        writeln!(w, "{pad}    {{").unwrap();
        writeln!(w, "{pad}        float e = frugl_bf16_load(e{c});").unwrap();
        for h in 0..bytes / 16 {
            writeln!(w, "{pad}        frugl_u4 y{h} = y{c}_{h};").unwrap();
        }
        for r in 0..QBLOCK {
            let y = match g.b.dtype {
                DType::Q4 if r < QBLOCK / 2 => format!("(float)((int)({} & 15u) - 8)", byte(r, 0)),
                DType::Q4 => format!("(float)((int)({} & 15u) - 8)", byte(r - QBLOCK / 2, 4)),
                _ => format!("(float)(int8_t)({})", byte(r, 0)),
            };
            writeln!(w, "{pad}        float y{r}_ = {y};").unwrap();
        }
        for i in 0..g.m {
            let terms: Vec<String> = (0..QBLOCK)
                .map(|r| {
                    let xv = match a4 {
                        true => format!("x{i}_{}.{}", r / 4, WORD[r % 4]),
                        false => x(g, i, &format!("q * {QBLOCK}u + {r}")),
                    };
                    format!("{xv} * y{r}_")
                })
                .collect();
            writeln!(
                w,
                "{pad}        s{i}_{c} = s{i}_{c} + ({}) * e;",
                pairwise(&terms)
            )
            .unwrap();
        }
        writeln!(w, "{pad}    }}").unwrap();
    }
    writeln!(w, "{pad}}}").unwrap();
}

/// Threads per column of C for a row of B of `chunks` loads: a power of
/// two up to [`BLOCK`], so that a lane has one load, or a few of a long
/// row. On a Tesla T4 that reads B a little faster than fewer lanes with
/// more loads each.
fn lanes(chunks: usize) -> usize {
    chunks.next_power_of_two().min(BLOCK)
}

/// The GEMV with B as stored, whose columns are those of C. The threads of
/// a block take up to [`COLS`] columns next to each other and split k
/// over up to [`SLICES`] slices, or [`LONG_SLICES`] of a long k: slice `s` adds the products of elements
/// `s`, `s + slices`, ... of k in order, and the first slice adds the sums
/// of all slices in order. A thread reads a quantized B one code at a
/// time, each with the scale of its block, since the blocks run along the
/// columns. Returns the blocks, the threads of a block and the phases.
fn along_columns(
    w: &mut String,
    addr: &[u64],
    g: &Gemm,
    tail: Option<&Tail>,
    offsets: &mut Vec<i64>,
) -> (usize, usize, usize) {
    let (k, n, m) = (g.k, g.n, g.m);
    let cols = n.next_power_of_two().min(COLS);
    let slices = match k >= LONG {
        true => LONG_SLICES.min(LONG_BLOCK / cols),
        false => k.next_power_of_two().min(SLICES).min(BLOCK / cols),
    };
    let block = cols * slices;
    // Blocks of a batch.
    let per = n.div_ceil(cols);
    if slices > 1 {
        writeln!(w, "{SUMS}{}];", m * block).unwrap();
    }
    writeln!(
        w,
        "    unsigned t_ = threadIdx.x, u_ = blockIdx.x, s_ = t_ / {cols}u;"
    )
    .unwrap();
    let batches = g.batch > 1;
    if batches {
        writeln!(w, "    unsigned p_ = u_ / {per}u;").unwrap();
        writeln!(w, "    unsigned j_ = u_ % {per}u * {cols}u + t_ % {cols}u;").unwrap();
    } else {
        writeln!(w, "    unsigned j_ = u_ * {cols}u + t_ % {cols}u;").unwrap();
    }
    writeln!(w, "    int live_ = j_ < {n}u;").unwrap();
    let k_ = match &g.k_limit {
        Some(l) => {
            limit(w, offsets, addr, "k_", k, l);
            "k_".to_string()
        }
        None => format!("{k}u"),
    };
    operands(w, offsets, addr, g, batches);
    writeln!(w, "    FRUGL_PHASE(0) {{").unwrap();
    writeln!(w, "        if (live_) {{").unwrap();
    let pad = "            ";
    for i in 0..m {
        writeln!(w, "{pad}float s{i} = 0.0f;").unwrap();
    }
    writeln!(w, "{pad}for (unsigned l = s_; l < {k_}; l += {slices}u) {{").unwrap();
    writeln!(
        w,
        "{pad}    float y = {};",
        y(g, &format!("(long)l * {} + j_", g.b.ld))
    )
    .unwrap();
    for i in 0..m {
        writeln!(w, "{pad}    s{i} = s{i} + {} * y;", x(g, i, "l")).unwrap();
    }
    writeln!(w, "{pad}}}").unwrap();
    for i in 0..m {
        if slices > 1 {
            writeln!(w, "{pad}pf_[{} + t_] = s{i};", i * block).unwrap();
        } else {
            put(w, g, tail, pad, "", (i, "j_"), &format!("s{i}"));
        }
    }
    writeln!(w, "        }}\n    }}").unwrap();
    if slices == 1 {
        return (g.batch * per, block, 1);
    }
    writeln!(w, "    FRUGL_SYNC;\n    FRUGL_PHASE(1) {{").unwrap();
    writeln!(w, "        if (live_ && s_ == 0) {{").unwrap();
    for i in 0..m {
        writeln!(w, "            float v{i} = pf_[{} + t_];", i * block).unwrap();
    }
    writeln!(w, "            for (unsigned q = 1; q < {slices}u; q++) {{").unwrap();
    for i in 0..m {
        writeln!(
            w,
            "                v{i} = v{i} + pf_[{} + t_ + q * {cols}u];",
            i * block
        )
        .unwrap();
    }
    writeln!(w, "            }}").unwrap();
    for i in 0..m {
        put(w, g, tail, pad, "", (i, "j_"), &format!("v{i}"));
    }
    writeln!(w, "        }}\n    }}").unwrap();
    (g.batch * per, block, 2)
}
