//! The text of the kernels of causal attention and of its gradients.
//!
//! Both work on tiles of [`Tiles::rows`] rows and [`Tiles::keys`] of the
//! other kind. A block copies its rows and a tile at a time to shared
//! memory, and each of its threads computes 4x4 products at a time from
//! there, which it keeps in registers. Tiles that the mask hides are left
//! out. The scores and probabilities of the whole attention are never in
//! memory.
//!
//! The attention has a block for each tile of queries of each head. It
//! reads the keys and values of a tile together and goes through them once.
//! As it finds a larger score in a row it scales what it has added up for
//! the row before (an online softmax, as in FlashAttention). It stores the
//! largest score of each row and one over the sum, so that the gradients
//! compute the probabilities tile by tile. These have a block for each tile
//! of keys of each head, which adds up the gradients of its keys and values
//! over the queries after them, and one for each tile of queries, which adds
//! up the gradients of its queries over the keys before them. Each gradient
//! has one block that writes it, so there are no atomics. The sum that the
//! gradient of a softmax subtracts from each row is that of the products of
//! the row's result and its gradient.
//!
//! The two bodies are in `attention_forward.cu` and `attention_backward.cu`
//! and what they call is in `frugl_cuda.h`. The text here gives them the
//! sizes as constants. An operand may be stored in f32 or f16. Each result
//! adds its products in an order that depends only on the sizes, so every
//! run gives the same bits.

use crate::MAX_GRID;
use crate::kernel::{GUARD, Kernel, digits};
use frugl_codegen_c::CgError;
use frugl_codegen_c::expr::literal;
use frugl_ir::DType;
use frugl_sched::{Access, Attention, KernelProgram};
use std::fmt::Write;

const FORWARD: &str = include_str!("attention_forward.cu");
const BACKWARD: &str = include_str!("attention_backward.cu");

/// How a block splits its work.
struct Tiles {
    /// Rows of a block and those of the other kind in a tile, multiples
    /// of 4.
    rows: usize,
    keys: usize,
    /// Threads that share 4 rows.
    lanes: usize,
}

/// The most rows, keys and lanes of the attention and of the gradients,
/// from measurements on a T4.
const FORWARD_TILES: [usize; 3] = [16, 64, 16];
const BACKWARD_TILES: [usize; 3] = [16, 32, 8];

/// Most shared memory that a block can declare.
const SHARED: usize = 48 << 10;

impl Tiles {
    /// The tiles for `t` positions, queries and keys of `d` columns and
    /// values of `e`, for the gradients if `grad`.
    fn of(t: usize, d: usize, e: usize, grad: bool) -> Tiles {
        let (d, e, t) = (
            d.next_multiple_of(4),
            e.next_multiple_of(4),
            t.next_multiple_of(4),
        );
        let [rows, keys, lanes] = if grad { BACKWARD_TILES } else { FORWARD_TILES };
        let (mut rows, mut keys) = (t.min(rows), t.min(keys));
        let bytes = |rows: usize, keys: usize| {
            let lanes = lanes.min(keys);
            4 * match grad {
                true => (rows + keys) * (d + e) + 2 * rows * keys + 3 * rows.max(keys),
                false => rows * d + keys * (d + e) + rows * keys + 2 * rows * lanes,
            }
        };
        while bytes(rows, keys) > SHARED && keys > 4 {
            match keys > rows {
                true => keys = (keys / 2).next_multiple_of(4),
                false => rows = (rows / 2).next_multiple_of(4),
            }
        }
        // As many as have work for the keys or the columns, but no more
        // than there are keys: the lanes meet in a tile of scores.
        let lanes = (keys.max(d).max(e) / 4)
            .next_power_of_two()
            .min(keys)
            .min(lanes);
        Tiles { rows, keys, lanes }
    }
}

/// The function that runs `a`. With `guard` it first reads the step status
/// and does nothing after a failure.
pub fn kernel(
    p: &KernelProgram,
    addr: &[u64],
    a: &Attention,
    guard: bool,
) -> Result<Kernel, CgError> {
    let heads: usize = a.batch.iter().product();
    let (r, tiles) = (a.batch.len(), Tiles::of(a.t, a.d, a.e, a.grad.is_some()));
    let Tiles { rows, keys, lanes } = tiles;
    // The gradients have blocks of keys, then as many of queries.
    let blocks = match a.grad {
        Some(_) => 2 * a.t.div_ceil(rows),
        None => a.t.div_ceil(rows),
    };
    let grid = heads.checked_mul(blocks).filter(|&n| n <= MAX_GRID);
    let (Some(grid), true) = (grid, a.t <= MAX_GRID / 2) else {
        return Err(CgError(format!(
            "attention of {} positions and {heads} heads is too large for one CUDA launch",
            a.t
        )));
    };

    let mut names = vec!["q", "k", "v", "y"];
    names.extend(a.norms.iter().map(|_| "norms"));
    if a.grad.is_some() {
        names.extend(["dy", "dq", "dk", "dv"]);
    }
    let operands: Vec<(&str, &Access, bool)> = (names.into_iter().zip(a.accesses()))
        .map(|(name, (x, _, written))| (name, x, written))
        .collect();

    let mut w = String::new();
    let args: String = (0..operands.len())
        .map(|k| format!(", long o{k}"))
        .collect();
    writeln!(w, "(uint8_t *A_{args})\n{{").unwrap();
    if guard {
        w.push_str(GUARD);
    }
    writeln!(
        w,
        "    enum {{ T = {}, D = {}, E = {}, R = {rows}, K = {keys}, L = {lanes}, N = R / 4 * L }};",
        a.t, a.d, a.e
    )
    .unwrap();
    // Columns with those that fill up the last 4, and the 4s of keys and
    // columns that a lane has.
    writeln!(
        w,
        "    enum {{ DW = (D + 3) / 4 * 4, EW = (E + 3) / 4 * 4 }};"
    )
    .unwrap();
    writeln!(
        w,
        "    enum {{ KG = (K / 4 + L - 1) / L, DG = (DW / 4 + L - 1) / L, EG = (EW / 4 + L - 1) / L }};"
    )
    .unwrap();
    writeln!(
        w,
        "    const float SCALE = {};",
        literal(a.scale as f64, DType::F32)
    )
    .unwrap();
    writeln!(w, "    unsigned head_ = blockIdx.x / {blocks}u;").unwrap();
    digits(&mut w, "    ", "head_", &a.batch, 0, "u");
    for (k, (name, x, written)) in operands.iter().enumerate() {
        let half = match p.buffer(x.buf).dtype {
            DType::F32 => 0,
            DType::F16 if *name != "norms" => 1,
            d => return Err(CgError(format!("an attention cannot read or write {d}"))),
        };
        let ty = ["float", "uint16_t"][half];
        let q = if *written { "" } else { "const " };
        let at: String = (x.strides[..r].iter().enumerate())
            .filter(|(_, s)| **s != 0)
            .map(|(i, s)| format!(" + i{i} * {s}"))
            .collect();
        writeln!(w, "    {q}{ty} *{name} = ({q}{ty} *)(A_ + o{k}){at};").unwrap();
        let up = name.to_ascii_uppercase();
        writeln!(w, "    const int {up}_F16 = {half};").unwrap();
        writeln!(w, "    const long {up}S = {};", x.strides[r]).unwrap();
    }
    if a.norms.is_none() {
        writeln!(w, "    float *const norms = NULL;").unwrap();
    }
    match a.grad {
        Some(_) => {
            let half = blocks / 2;
            writeln!(w, "    const int blk_ = (int)(blockIdx.x % {blocks}u);").unwrap();
            writeln!(w, "    const int kv = blk_ < {half};").unwrap();
            writeln!(w, "    const int r0 = (kv ? blk_ : blk_ - {half}) * R;").unwrap();
        }
        None => writeln!(w, "    const int r0 = (int)(blockIdx.x % {blocks}u) * R;").unwrap(),
    }
    w.push_str(if a.grad.is_some() { BACKWARD } else { FORWARD });
    writeln!(w, "}}").unwrap();

    // The most that a block goes through: all tiles of keys, or of
    // queries for the first block of keys.
    let tiles = a.t.div_ceil(keys);
    let phases = match a.grad {
        Some(_) => 2 + 3 * tiles,
        None => 1 + 4 * tiles,
    };
    let offset = |x: &Access| {
        let size = p.buffer(x.buf).dtype.size() as i64;
        addr[x.buf.index()] as i64 + x.offset as i64 * size
    };
    Ok(Kernel {
        text: w,
        offsets: operands.iter().map(|(_, x, _)| offset(x)).collect(),
        grid,
        block: rows / 4 * lanes,
        phases,
    })
}
