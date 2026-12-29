//! The text of the kernels of a [`Masked`] attention, forward and backward.
//!
//! A block of 128 threads has [`SIDE`] queries, or for the gradients of the
//! keys and the values as many keys, and goes over the tiles of the other
//! side. It first loads which of them keep any pair and goes past the others.
//! Each warp has 16 of the rows, in f16 in registers, and the tensor cores
//! multiply them by the tile in shared memory. The scores come out where the
//! next product needs the weights, so no score leaves the registers of its
//! thread.
//!
//! The kernel of the outputs scales its sums whenever a later key has a
//! larger score, as the one of a prompt does (see `attention.rs`). It also
//! stores the log of the sum of the exponentials of each query, with which
//! the backward pass computes a weight at once. All exponentials and logs are
//! to the base 2, which a GPU has an instruction for. The scale of the scores
//! holds the rest. All products are of f16
//! values that are scaled by a power of two for each row of a tile, and all
//! sums are in f32. A thread adds to sums of its own only, so a run gives the
//! same bits each time.
//!
//! The rows of a tile are an odd multiple of four words long, so that threads
//! that load from it at once read different banks of shared memory.
//!
//! The text is the common subset of C99 and CUDA C++, as that of the loop
//! kernels (see `kernel.rs`).

use crate::MAX_GRID;
use crate::kernel::Kernel;
use frugl_codegen_c::CgError;
use frugl_codegen_c::expr::literal;
use frugl_ir::DType;
use frugl_sched::{Masked, Matrix, Part, SIDE};
use std::fmt::Write;

/// What the weights are multiplied by before f16 rounds them (see
/// `attention.rs`).
const UP: usize = 1 << UP_LOG;

/// The words of a row of a tile that holds one value of each of its rows, as
/// pairs in f16.
const COL: usize = SIDE / 2 + 4;

/// The power of two in [`UP`], which the exponents hold.
const UP_LOG: usize = 15;

/// The words of a row of `values` f16 values in a tile.
fn row(values: usize) -> usize {
    ((values / 8) | 1) * 4
}

/// The kernel of `a` with buffers at the arena offsets `addr`.
pub fn kernel(addr: &[u64], a: &Masked) -> Result<Kernel, CgError> {
    let (rows, across) = match a.part {
        Part::Keys => (a.keys, a.m),
        _ => (a.m, a.keys),
    };
    let grid = a.batch * rows / SIDE;
    if grid > MAX_GRID || a.m.max(a.keys) > i32::MAX as usize {
        return Err(CgError(format!(
            "an attention of {} x {} rows and {} keys is too large for one CUDA launch",
            a.batch, a.m, a.keys
        )));
    }
    let names: &[&str] = match a.part {
        Part::Values => &["mask", "any", "q", "k", "v"],
        Part::Queries => &["mask", "any", "q", "k", "v", "logs", "o", "g"],
        Part::Keys => &["mask", "any", "q", "k", "v", "logs", "sums", "g"],
    };
    let to: &[&str] = match a.part {
        Part::Values => &["to", "logs"],
        Part::Queries => &["dq", "sums"],
        Part::Keys => &["dk", "dv"],
    };
    let args: Vec<String> = (names.iter().chain(to))
        .map(|n| format!("long {n}_at"))
        .collect();
    let matrices = a.reads.iter().chain(a.writes.iter().map(|w| &w.0));
    let offsets = matrices
        .map(|m| (addr[m.buf.index()] + (m.offset * m.dtype.size()) as u64) as i64)
        .collect();
    // The matrix of the mask that batch `p_` reads.
    let mut matrix = String::from("0");
    for (i, &(n, moves)) in a.batches.iter().enumerate() {
        let below: usize = a.batches[i + 1..].iter().map(|b| b.0).product();
        if n > 1 && moves != 0 {
            write!(matrix, " + p_ / {below} % {n} * {moves}L").unwrap();
        }
    }
    let (wide, high) = (a.keys / SIDE, a.m / SIDE);
    let (live, pair) = match a.part {
        Part::Keys => (
            format!("(w_ * {high} + i) * {wide} + a_ / {SIDE}"),
            format!(
                "((w_ * {} + {SIDE} * b + i / 4) * {}L + a_) + i % 4 * 16",
                a.m, a.keys
            ),
        ),
        _ => (
            format!("(w_ * {high} + a_ / {SIDE}) * {wide} + i"),
            format!(
                "(w_ * {} + a_ + i / 4) * {}L + {SIDE} * b + i % 4 * 16",
                a.m, a.keys
            ),
        ),
    };
    let scale = literal(a.scale as f64, DType::F32);
    let to_log = literal(a.scale as f64 * std::f64::consts::LOG2_E, DType::F32);
    let (body, each) = match a.part {
        Part::Values => (values(a, &to_log), 6),
        Part::Queries => (queries(a, &scale, &to_log), 5),
        Part::Keys => (keys(a, &scale, &to_log), 5),
    };
    let Body {
        shared,
        regs,
        start,
        load,
        tile,
        end,
    } = body;
    let (blocks, tiles) = (rows / SIDE, across / SIDE);
    let phases = 3 + each * tiles + 1;
    let text = format!(
        r#"(uint8_t *A_, {args})
{{
    /* Which tiles keep a pair, and a bit for each pair that this one keeps. */
    FRUGL_SHARED uint8_t live_[{tiles}];
    FRUGL_SHARED uint32_t keep_[{SIDE} * 2];
{shared}
    unsigned g_ = threadIdx.x / 4 % 8, l_ = threadIdx.x % 4, b, i, j, s;
    /* The batch, its matrix of the mask, the first row of the block and the
     * first of the two rows of this thread. The second is 8 rows on. */
    long p_ = blockIdx.x / {blocks}, w_ = {matrix};
    unsigned a_ = blockIdx.x % {blocks} * {SIDE}, r_ = a_ + threadIdx.x / 32 * 16 + g_;
{regs}
    FRUGL_PHASE(0) {{
        for (i = threadIdx.x; i < {tiles}; i += 128)
            live_[i] = ((const float *)(A_ + any_at))[{live}] != 0.0f;
{start}
    FRUGL_STEPS(b, 3, {each}, {tiles}) {{
        if (!live_[b])
            continue;
        FRUGL_PHASE(3 + {each} * (int)b) {{
            for (i = threadIdx.x; i < {SIDE} * 4; i += 128) {{
                frugl_u4 x = frugl_load_u4((const uint16_t *)(A_ + mask_at + {pair}));
                /* The four bytes of a word, each 0 or 1, meet in its top bits. */
                ((uint16_t *)keep_)[i] = (uint16_t)(
                    x.x * 0x10204080u >> 28 | x.y * 0x10204080u >> 28 << 4
                    | x.z * 0x10204080u >> 28 << 8 | x.w * 0x10204080u >> 28 << 12);
            }}
{load}
        }}
        FRUGL_SYNC;
{tile}
        /* The next tile takes the place of this one. */
        FRUGL_SYNC;
    }}
    FRUGL_PHASE({}) {{
{end}
    }}
}}
"#,
        phases - 1,
        args = args.join(", "),
    );
    Ok(Kernel {
        text,
        offsets,
        grid,
        block: 128,
        phases,
    })
}

/// The parts of the text that differ between the three kernels.
struct Body {
    shared: String,
    regs: String,
    /// The rest of phase 0 and the phases 1 and 2.
    start: String,
    load: String,
    /// The phases of a tile after the first.
    tile: String,
    end: String,
}

/// Loads the rows of the block of f16 buffer `from` to registers `to`.
fn own(to: &str, from: &str, rows: usize, values: usize) -> String {
    format!(
        r#"        FRUGL_UNROLL_ALL
        for (j = 0; j < {}; j++)
            {to}[j] = ((const uint32_t *)(A_ + {from}_at))[(p_ * {rows} + r_ + j % 2 * 8) * {}
                                                       + j / 2 * 4 + l_];"#,
        values / 4,
        values / 2,
    )
}

/// Loads a tile of f16 buffer `from` as rows, if `rows` names one, and as
/// columns, if `cols` does.
fn tile(from: &str, len: usize, values: usize, rows: Option<&str>, cols: Option<&str>) -> String {
    let chunks = values / 8;
    let mut s = format!(
        r#"            for (i = threadIdx.x; i < {} * {chunks}; i += 128) {{
                unsigned r = i / {chunks} * 2, c = i % {chunks};
                const uint16_t *f = (const uint16_t *)(A_ + {from}_at)
                                    + (p_ * {len} + {SIDE} * b + r) * {values} + c * 8;
                frugl_u4 x = frugl_load_u4(f), y = frugl_load_u4(f + {values});
"#,
        SIDE / 2,
    );
    if let Some(rows) = rows {
        let wide = row(values) / 4;
        writeln!(
            s,
            "                {rows}[r * {wide} + c] = x, {rows}[(r + 1) * {wide} + c] = y;"
        )
        .unwrap();
    }
    if let Some(cols) = cols {
        s += &turned(cols);
    }
    s + "            }"
}

/// Stores values `8 * c` to `8 * c + 7` of rows `r` and `r + 1`, in `x` and
/// `y`, as columns.
fn turned(cols: &str) -> String {
    let mut s = format!(
        "                uint32_t *t = {cols} + c * {} + r / 2;\n",
        8 * COL
    );
    for (i, w) in ["x", "y", "z", "w"].iter().enumerate() {
        let (lo, hi) = (2 * i * COL, (2 * i + 1) * COL);
        writeln!(
            s,
            "                t[{lo}] = (x.{w} & 0xffffu) | y.{w} << 16;\n                \
             t[{hi}] = x.{w} >> 16 | (y.{w} & 0xffff0000u);"
        )
        .unwrap();
    }
    s
}

/// The lines that set `to[4 * j + i]` for column `8 * j + 2 * l_ + i % 2` of
/// the tile and row `r_ + i / 2 * 8`: the products of the rows in `a`, each
/// of `values`, and those of tile `rows`.
fn products(to: &str, a: &str, rows: &str, values: usize) -> String {
    let wide = row(values);
    format!(
        r#"                FRUGL_UNROLL_ALL
                for (i = 0; i < 4; i++)
                    {to}[4 * j + i] = 0.0f;
                FRUGL_UNROLL_ALL
                for (s = 0; s < {}; s++)
                    FRUGL_MMA({to}, 4 * j, {a}, 2 * s, {rows}, 8 * j * {wide} + 4 * s, {wide});"#,
        values / 8,
    )
}

/// The lines that set `to[4 * j + i]`, for `values` columns, to the sums over
/// the tile of the weights `a` times the columns in `cols`.
fn sums(to: &str, a: &str, cols: &str, values: usize) -> String {
    format!(
        r#"            FRUGL_UNROLL_ALL
            for (j = 0; j < {}; j++) {{
                FRUGL_UNROLL_ALL
                for (s = 0; s < {SIDE} / 8; s++)
                    FRUGL_MMA({to}, 4 * j, {a}, 2 * s, {cols}, 8 * j * {COL} + 4 * s, {COL});
            }}"#,
        values / 8,
    )
}

/// Adds the sums `from` of a tile, scaled by `by[i]`, to `to`.
fn gather(to: &str, from: &str, by: &str, values: usize) -> String {
    format!(
        r#"            FRUGL_UNROLL_ALL
            for (j = 0; j < {}; j++)
                {to}[j] = {to}[j] + {from}[j] * {by};"#,
        values / 2,
    )
}

/// Lines that store the rows of the block, `value` for each, to `to` or add
/// them to it.
fn store(to: &str, value: &str, values: usize, (m, adds): &(Matrix, bool)) -> String {
    format!(
        r#"        FRUGL_UNROLL_ALL
        for (j = 0; j < {}; j++) {{
            float *t = (float *)(A_ + {to}_at) + p_ * {} + (long)(r_ + j % 4 / 2 * 8) * {}
                       + j / 4 * 8 + 2 * l_ + j % 2;
            *t = {}{value};
        }}"#,
        values / 2,
        m.batch_stride,
        m.ld,
        if *adds { "*t + " } else { "" },
    )
}

fn zero(regs: &str, n: usize) -> String {
    format!(
        "        FRUGL_UNROLL_ALL\n        for (j = 0; j < {n}; j++)\n            {regs}[j] = 0.0f;"
    )
}

/// The largest of `x[i]` of the four threads of a row, for `i` below `n`, in
/// two phases from `phase` on: the second one goes on with `y` as the value.
fn largest(x: &str, n: usize, phase: &str, next: usize) -> String {
    format!(
        r#"        FRUGL_PHASE({phase}{next}) {{
            FRUGL_UNROLL_ALL
            for (i = 0; i < {n}; i++) {{
                float y = FRUGL_QUAD({x}, i, 1);
                {x}[{n} + i] = fmaxf({x}[i], y);
            }}
        }}
        FRUGL_PHASE({phase}{}) {{
            FRUGL_UNROLL_ALL
            for (i = 0; i < {n}; i++) {{
                float y = FRUGL_QUAD({x}, {n} + i, 2);
                y = fmaxf({x}[{n} + i], y);"#,
        next + 1,
    )
}

fn values(a: &Masked, to_log: &str) -> Body {
    let Masked { m, k, n, keys, .. } = *a;
    let half = SIDE / 2;
    let shared = format!(
        "    FRUGL_SHARED frugl_u4 k_[{SIDE} * {}];\n    \
         FRUGL_SHARED uint32_t v_[{n} * {COL}];",
        row(k) / 4,
    );
    let regs = format!(
        "    /* The queries, scores, weights, weighed values, largest scores and\n     \
         * sums of weights. */\n    \
         FRUGL_REGS(uint32_t, q_, {});\n    \
         FRUGL_REGS(float, s_, {half});\n    \
         FRUGL_REGS(uint32_t, p, {});\n    \
         FRUGL_REGS(float, o_, {});\n    \
         FRUGL_REGS(float, u_, 6);\n    \
         FRUGL_REGS(float, z_, 6);",
        k / 4,
        half / 2,
        n / 2,
    );
    let start = format!(
        "{}\n{}\n        u_[4] = u_[5] = -INFINITY;\n        z_[4] = z_[5] = 0.0f;\n    }}\n    \
         FRUGL_SYNC;",
        own("q_", "q", m, k),
        zero("o_", n / 2),
    );
    let load = [
        tile("k", keys, k, Some("k_"), None),
        tile("v", keys, n, None, Some("v_")),
    ]
    .join("\n");
    let products = products("s_", "q_", "((const uint32_t *)k_)", k);
    let largest = largest("u_", 2, "3 + 6 * (int)b + ", 2);
    let sums = sums("o_", "p", "v_", n);
    let tile = format!(
        r#"        FRUGL_PHASE(4 + 6 * (int)b) {{
            u_[0] = u_[1] = -INFINITY;
            FRUGL_UNROLL_ALL
            for (j = 0; j < {SIDE} / 8; j++) {{
{products}
                FRUGL_UNROLL_ALL
                for (i = 0; i < 4; i++) {{
                    unsigned r = threadIdx.x / 32 * 16 + g_ + i / 2 * 8;
                    uint32_t on = keep_[r * 2 + j / 4] >> (2 * l_);
                    float y = s_[4 * j + i] * {to_log};
                    y = on >> (j % 4 * 8 + i % 2) & 1 ? y : -INFINITY;
                    s_[4 * j + i] = y;
                    u_[i / 2] = fmaxf(u_[i / 2], y);
                }}
            }}
        }}
{largest}
                float was = u_[4 + i], by;
                y = y > was ? y : was;
                /* Both are -INFINITY before the first key that is kept. */
                by = y == was ? 1.0f : exp2f(was - y);
                u_[4 + i] = y;
                z_[4 + i] = z_[4 + i] * by;
                z_[i] = 0.0f;
                /* The weights times {UP}. That of a hidden pair is 0. */
                y = y == -INFINITY ? 0.0f : y - {UP_LOG}.0f;
                FRUGL_UNROLL_ALL
                for (j = 0; j < {n} / 8; j++) {{
                    o_[4 * j + 2 * i] = o_[4 * j + 2 * i] * by;
                    o_[4 * j + 2 * i + 1] = o_[4 * j + 2 * i + 1] * by;
                }}
                FRUGL_UNROLL_ALL
                for (j = 0; j < {SIDE} / 8; j++) {{
                    float c = exp2f(s_[4 * j + 2 * i] - y), d = exp2f(s_[4 * j + 2 * i + 1] - y);
                    z_[i] = z_[i] + (c + d);
                    p[2 * j + i] = frugl_cuda_pair(c, d);
                }}
            }}
        }}
        FRUGL_PHASE(7 + 6 * (int)b) {{
            z_[2] = z_[0] + FRUGL_QUAD(z_, 0, 1);
            z_[3] = z_[1] + FRUGL_QUAD(z_, 1, 1);
        }}
        FRUGL_PHASE(8 + 6 * (int)b) {{
            z_[4] = z_[4] + (z_[2] + FRUGL_QUAD(z_, 2, 2));
            z_[5] = z_[5] + (z_[3] + FRUGL_QUAD(z_, 3, 2));
{sums}
        }}"#,
    );
    let end = format!(
        r#"{}
        if (l_ == 0) {{
            float *t = (float *)(A_ + logs_at) + p_ * {m} + r_;
            t[0] = u_[4] - {UP_LOG}.0f + log2f(z_[4]);
            t[8] = u_[5] - {UP_LOG}.0f + log2f(z_[5]);
        }}"#,
        store("to", "o_[j] / z_[4 + j % 4 / 2]", n, &a.writes[0],),
    );
    Body {
        shared,
        regs,
        start,
        load,
        tile,
        end,
    }
}

fn queries(a: &Masked, scale: &str, to_log: &str) -> Body {
    let Masked { m, k, n, keys, .. } = *a;
    let half = SIDE / 2;
    let shared = format!(
        "    FRUGL_SHARED frugl_u4 k_[{SIDE} * {}], v_[{SIDE} * {}];\n    \
         FRUGL_SHARED uint32_t kt_[{k} * {COL}];",
        row(k) / 4,
        row(n) / 4,
    );
    let regs = format!(
        "    /* The queries, the gradients of the outputs in f32 and f16, scores,\n     \
         * their gradients in f32 and f16 and the sums of a tile and of all. */\n    \
         FRUGL_REGS(uint32_t, q_, {});\n    \
         FRUGL_REGS(float, x, {});\n    \
         FRUGL_REGS(uint32_t, gr_, {});\n    \
         FRUGL_REGS(float, s_, {half});\n    \
         FRUGL_REGS(float, e_, {half});\n    \
         FRUGL_REGS(uint32_t, d_, {});\n    \
         FRUGL_REGS(float, c_, {});\n    \
         FRUGL_REGS(float, o_, {});\n    \
         /* Largest magnitudes, g . o, the logs and the scales. */\n    \
         FRUGL_REGS(float, h_, 4);\n    \
         FRUGL_REGS(float, y_, 6);\n    \
         FRUGL_REGS(float, z_, 2);\n    \
         FRUGL_REGS(float, u_, 4);",
        k / 4,
        n / 2,
        n / 4,
        half / 2,
        k / 2,
        k / 2,
    );
    let start = format!(
        r#"{}
{}
        h_[0] = h_[1] = y_[0] = y_[1] = 0.0f;
        FRUGL_UNROLL_ALL
        for (j = 0; j < {n} / 2; j++) {{
            long r = r_ + j % 4 / 2 * 8, c = j / 4 * 8 + 2 * l_ + j % 2;
            float g = ((const float *)(A_ + g_at))[p_ * {gs} + r * {gd} + c];
            x[j] = g;
            h_[j % 4 / 2] = fabsf(g) > h_[j % 4 / 2] ? fabsf(g) : h_[j % 4 / 2];
            y_[j % 4 / 2] = y_[j % 4 / 2] + g * ((const float *)(A_ + o_at))[p_ * {os} + r * {od} + c];
        }}
        z_[0] = ((const float *)(A_ + logs_at))[p_ * {m} + r_];
        z_[1] = ((const float *)(A_ + logs_at))[p_ * {m} + r_ + 8];
    }}
    FRUGL_PHASE(1) {{
        FRUGL_UNROLL_ALL
        for (i = 0; i < 2; i++) {{
            float y = FRUGL_QUAD(h_, i, 1);
            h_[2 + i] = y > h_[i] ? y : h_[i];
            y_[2 + i] = y_[i] + FRUGL_QUAD(y_, i, 1);
        }}
    }}
    FRUGL_PHASE(2) {{
        FRUGL_UNROLL_ALL
        for (i = 0; i < 2; i++) {{
            float y = FRUGL_QUAD(h_, 2 + i, 2);
            int up = frugl_cuda_up(frugl_bits(y > h_[2 + i] ? y : h_[2 + i]), 100);
            u_[i] = frugl_cuda_pow2(up);
            u_[2 + i] = frugl_cuda_pow2(-up);
            y_[4 + i] = (y_[2 + i] + FRUGL_QUAD(y_, 2 + i, 2)) * u_[i];
            FRUGL_UNROLL_ALL
            for (j = 0; j < {n} / 8; j++)
                gr_[2 * j + i] = frugl_cuda_pair(x[4 * j + 2 * i] * u_[i],
                                                 x[4 * j + 2 * i + 1] * u_[i]);
        }}
    }}
    FRUGL_SYNC;"#,
        own("q_", "q", m, k),
        zero("o_", k / 2),
        os = a.reads[6].batch_stride,
        od = a.reads[6].ld,
        gs = a.reads[7].batch_stride,
        gd = a.reads[7].ld,
    );
    let load = [
        tile("k", keys, k, Some("k_"), Some("kt_")),
        tile("v", keys, n, Some("v_"), None),
    ]
    .join("\n");
    let scores = products("s_", "q_", "((const uint32_t *)k_)", k);
    let slopes = products("e_", "gr_", "((const uint32_t *)v_)", n);
    let largest = largest("h_", 2, "3 + 5 * (int)b + ", 2);
    let tile = format!(
        r#"        FRUGL_PHASE(4 + 5 * (int)b) {{
            h_[0] = h_[1] = 0.0f;
            FRUGL_UNROLL_ALL
            for (j = 0; j < {SIDE} / 8; j++) {{
{scores}
{slopes}
                FRUGL_UNROLL_ALL
                for (i = 0; i < 4; i++) {{
                    unsigned r = threadIdx.x / 32 * 16 + g_ + i / 2 * 8;
                    uint32_t on = keep_[r * 2 + j / 4] >> (2 * l_);
                    float y = exp2f(fmaf(s_[4 * j + i], {to_log}, -z_[i / 2]));
                    y = y * (e_[4 * j + i] - y_[4 + i / 2]);
                    y = on >> (j % 4 * 8 + i % 2) & 1 ? y : 0.0f;
                    e_[4 * j + i] = y;
                    h_[i / 2] = fmaxf(h_[i / 2], fabsf(y));
                }}
            }}
        }}
{largest}
                int up = frugl_cuda_up(frugl_bits(y), 100);
                h_[i] = frugl_cuda_pow2(-up);
                FRUGL_UNROLL_ALL
                for (j = 0; j < {SIDE} / 8; j++)
                    d_[2 * j + i] = frugl_cuda_pair(e_[4 * j + 2 * i] * frugl_cuda_pow2(up),
                                                    e_[4 * j + 2 * i + 1] * frugl_cuda_pow2(up));
            }}
        }}
        FRUGL_PHASE(7 + 5 * (int)b) {{
    {}
{}
{}
        }}"#,
        zero("c_", k / 2).replace("\n", "\n    "),
        sums("c_", "d_", "kt_", k),
        gather("o_", "c_", "h_[j % 4 / 2]", k),
    );
    let end = format!(
        r#"{}
        if (l_ == 0) {{
            float *t = (float *)(A_ + sums_at) + 2 * (p_ * {m} + r_);
            t[0] = y_[4], t[1] = u_[0];
            t[16] = y_[5], t[17] = u_[1];
        }}"#,
        store(
            "dq",
            &format!("{scale} * o_[j] * u_[2 + j % 4 / 2]"),
            k,
            &a.writes[0],
        ),
    );
    Body {
        shared,
        regs,
        start,
        load,
        tile,
        end,
    }
}

fn keys(a: &Masked, scale: &str, to_log: &str) -> Body {
    let Masked { m, k, n, keys, .. } = *a;
    let half = SIDE / 2;
    let shared = format!(
        "    FRUGL_SHARED frugl_u4 q_[{SIDE} * {}], gr_[{SIDE} * {}];\n    \
         FRUGL_SHARED uint32_t qt_[{k} * {COL}], gt_[{n} * {COL}];\n    \
         /* The log of each query, which holds the scale of its gradient, and g . o. */\n    \
         FRUGL_SHARED float z_[{SIDE}], y_[{SIDE}];",
        row(k) / 4,
        row(n) / 4,
    );
    let regs = format!(
        "    /* The keys and values, scores, their gradients, both in f16, the sums\n     \
         * of a tile and of all, and largest magnitudes. */\n    \
         FRUGL_REGS(uint32_t, k_, {});\n    \
         FRUGL_REGS(uint32_t, v_, {});\n    \
         FRUGL_REGS(float, s_, {half});\n    \
         FRUGL_REGS(float, e_, {half});\n    \
         FRUGL_REGS(uint32_t, p, {});\n    \
         FRUGL_REGS(uint32_t, d_, {});\n    \
         FRUGL_REGS(float, ck_, {});\n    \
         FRUGL_REGS(float, cv_, {});\n    \
         FRUGL_REGS(float, dk_, {});\n    \
         FRUGL_REGS(float, dv_, {});\n    \
         FRUGL_REGS(float, h_, 8);",
        k / 4,
        n / 4,
        half / 2,
        half / 2,
        k / 2,
        n / 2,
        k / 2,
        n / 2,
    );
    let start = format!(
        "{}\n{}\n{}\n{}\n    }}\n    FRUGL_SYNC;",
        own("k_", "k", keys, k),
        own("v_", "v", keys, n),
        zero("dk_", k / 2),
        zero("dv_", n / 2),
    );
    let load = format!(
        r#"            for (i = threadIdx.x; i < {SIDE}; i += 128) {{
                long r = p_ * {m} + {SIDE} * b + i;
                uint32_t up = frugl_bits(((const float *)(A_ + sums_at))[2 * r + 1]);
                z_[i] = ((const float *)(A_ + logs_at))[r] + (float)((int)(up >> 23) - 127);
                y_[i] = ((const float *)(A_ + sums_at))[2 * r];
            }}
{}
            for (i = threadIdx.x; i < {half} * {chunks}; i += 128) {{
                unsigned r = i / {chunks} * 2, c = i % {chunks};
                long at = {SIDE} * b + r;
                const float *f = (const float *)(A_ + g_at) + p_ * {gs} + at * {gd} + c * 8;
                const float *up = (const float *)(A_ + sums_at) + 2 * (p_ * {m} + at) + 1;
                frugl_u4 x, y;
                x.x = frugl_cuda_pair(f[0] * up[0], f[1] * up[0]);
                x.y = frugl_cuda_pair(f[2] * up[0], f[3] * up[0]);
                x.z = frugl_cuda_pair(f[4] * up[0], f[5] * up[0]);
                x.w = frugl_cuda_pair(f[6] * up[0], f[7] * up[0]);
                f += {gd};
                y.x = frugl_cuda_pair(f[0] * up[2], f[1] * up[2]);
                y.y = frugl_cuda_pair(f[2] * up[2], f[3] * up[2]);
                y.z = frugl_cuda_pair(f[4] * up[2], f[5] * up[2]);
                y.w = frugl_cuda_pair(f[6] * up[2], f[7] * up[2]);
                gr_[r * {wide} + c] = x, gr_[(r + 1) * {wide} + c] = y;
{}            }}"#,
        tile("q", m, k, Some("q_"), Some("qt_")),
        turned("gt_"),
        chunks = n / 8,
        gs = a.reads[7].batch_stride,
        gd = a.reads[7].ld,
        wide = row(n) / 4,
    );
    let scores = products("s_", "k_", "((const uint32_t *)q_)", k);
    let slopes = products("e_", "v_", "((const uint32_t *)gr_)", n);
    let largest = largest("h_", 4, "3 + 5 * (int)b + ", 2);
    let tile = format!(
        r#"        FRUGL_PHASE(4 + 5 * (int)b) {{
            h_[0] = h_[1] = h_[2] = h_[3] = 0.0f;
            FRUGL_UNROLL_ALL
            for (j = 0; j < {SIDE} / 8; j++) {{
{scores}
{slopes}
                FRUGL_UNROLL_ALL
                for (i = 0; i < 4; i++) {{
                    unsigned c = 8 * j + 2 * l_ + i % 2;
                    unsigned r = threadIdx.x / 32 * 16 + g_ + i / 2 * 8;
                    uint32_t on = keep_[c * 2 + r / 32] >> (r - i / 2 * 8) % 32;
                    float y = exp2f(fmaf(s_[4 * j + i], {to_log}, -z_[c]));
                    float x = y * (e_[4 * j + i] - y_[c]);
                    y = on >> i / 2 * 8 & 1 ? y : 0.0f;
                    x = on >> i / 2 * 8 & 1 ? x : 0.0f;
                    s_[4 * j + i] = y;
                    e_[4 * j + i] = x;
                    h_[i / 2] = fmaxf(h_[i / 2], y);
                    h_[2 + i / 2] = fmaxf(h_[2 + i / 2], fabsf(x));
                }}
            }}
        }}
{largest}
                int up = frugl_cuda_up(frugl_bits(y), 100);
                const float *f = (i < 2 ? s_ : e_) + i % 2 * 2;
                uint32_t *t = (i < 2 ? p : d_) + i % 2;
                h_[i] = frugl_cuda_pow2(-up);
                FRUGL_UNROLL_ALL
                for (j = 0; j < {SIDE} / 8; j++)
                    t[2 * j] = frugl_cuda_pair(f[4 * j] * frugl_cuda_pow2(up),
                                               f[4 * j + 1] * frugl_cuda_pow2(up));
            }}
        }}
        FRUGL_PHASE(7 + 5 * (int)b) {{
    {}
    {}
{}
{}
{}
{}
        }}"#,
        zero("ck_", k / 2).replace("\n", "\n    "),
        zero("cv_", n / 2).replace("\n", "\n    "),
        sums("ck_", "d_", "qt_", k),
        sums("cv_", "p", "gt_", n),
        gather("dk_", "ck_", "h_[2 + j % 4 / 2]", k),
        gather("dv_", "cv_", "h_[j % 4 / 2]", n),
    );
    let end = [
        store("dk", &format!("{scale} * dk_[j]"), k, &a.writes[0]),
        store("dv", "dv_[j]", n, &a.writes[1]),
    ]
    .join("\n");
    Body {
        shared,
        regs,
        start,
        load,
        tile,
        end,
    }
}
