//! The text of the kernels of causal attention and of its gradients.
//!
//! Both work on tiles of [`Tiles::rows`] queries and [`Tiles::keys`] keys.
//! A block copies the queries and the keys of a tile to shared memory, and
//! each of its threads computes 4x4 scores at a time from there, which it
//! keeps in registers. Tiles that the mask hides are left out. The scores
//! and probabilities of the whole attention are never in memory.
//!
//! The attention has a block for each tile of queries of each head. It goes
//! through the keys once. As it finds a larger score in a row it scales what
//! it has added up for the row before (an online softmax, as in
//! FlashAttention). It stores the largest score of each row and one over the
//! sum, so that the gradients compute the probabilities tile by tile. These
//! have a block for each head, since every query adds to the gradients of
//! the keys and values before it. The sum that the gradient of a softmax
//! subtracts from each row is that of the products of the row's result and
//! its gradient.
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
    /// Queries and keys of a tile, multiples of 4.
    rows: usize,
    keys: usize,
    /// Threads that share 4 queries.
    lanes: usize,
}

/// The most of each, from measurements on a T4.
const ROWS: usize = 32;
const KEYS: usize = 32;
const LANES: usize = 8;

/// Most shared memory of a block: half of what a T4 has for the blocks of
/// one processor, so that two run there at once.
const SHARED: usize = 32 << 10;

impl Tiles {
    /// The tiles for `t` positions with rows of `w` columns.
    fn of(t: usize, w: usize) -> Tiles {
        let (w, t) = (w.next_multiple_of(4), t.next_multiple_of(4));
        let (mut rows, mut keys) = (t.min(ROWS), t.min(KEYS));
        let bytes = |rows: usize, keys: usize| 4 * ((rows + keys) * w + rows * keys);
        while bytes(rows, keys) > SHARED && keys > 4 {
            match keys > rows {
                true => keys = (keys / 2).next_multiple_of(4),
                false => rows = (rows / 2).next_multiple_of(4),
            }
        }
        // As many as have work for the keys or the columns, but no more
        // than there are keys: the lanes meet in a tile of scores.
        let lanes = (keys.max(w) / 4).next_power_of_two().min(keys).min(LANES);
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
    let (r, tiles) = (a.batch.len(), Tiles::of(a.t, a.d.max(a.e)));
    let Tiles { rows, keys, lanes } = tiles;
    let blocks = match a.grad {
        Some(_) => 1,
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
    if a.grad.is_none() {
        writeln!(w, "    const int r0 = (int)(blockIdx.x % {blocks}u) * R;").unwrap();
    }
    w.push_str(if a.grad.is_some() { BACKWARD } else { FORWARD });
    writeln!(w, "}}").unwrap();

    // The tiles that a block of the gradients goes through.
    let seen = |r0: usize| (r0 + rows).min(a.t).div_ceil(keys);
    let phases = match a.grad {
        Some(_) => (0..a.t).step_by(rows).map(|r0| 3 + 7 * seen(r0)).sum(),
        None => 2 + 7 * a.t.div_ceil(keys),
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
