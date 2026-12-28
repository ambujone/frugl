//! The text of the kernel of an [`Attention`]: a prompt that is read into a
//! KV cache in f16.
//!
//! A block of 128 threads computes [`SIDE`] rows of C. It goes over the keys
//! [`SIDE`] at a time and keeps the largest score, the sum of the weights and
//! the sums of the weighed values of each row as if there were no keys after
//! them. When a later key has a larger score, all three are scaled to it. So
//! no score leaves the registers of its thread. This is the way of
//! FlashAttention (Dao et al., <https://arxiv.org/abs/2205.14135>) with the
//! tile sizes that suit the small shared memory of a T4.
//!
//! Each warp has 16 of the rows. The tensor cores multiply their queries,
//! which stay in registers in f16, by a tile of keys in shared memory. The
//! scores come out where the next product needs its weights, so these are
//! only rounded to f16. The tile of values then takes the place of that of
//! the keys. Rows of a tile are a few words longer than a power of two, so
//! that the threads that load from it at once read different banks.
//!
//! Before a tile is loaded the block reads its mask and goes on if no row
//! keeps any key, as with the tokens after those of the block or outside a
//! sliding window. It stops at the limit of the cache.
//!
//! The text is the common subset of C99 and CUDA C++, as that of the loop
//! kernels (see `kernel.rs`).

use crate::MAX_GRID;
use crate::kernel::Kernel;
use frugl_codegen_c::CgError;
use frugl_codegen_c::expr::literal;
use frugl_ir::DType;
use frugl_sched::{Attention, Matrix};
use std::fmt::Write;

/// The rows and the keys that a block takes at once.
const SIDE: usize = 64;

/// What the weights are multiplied by before f16 rounds them. The largest is
/// 1 before that. A key that takes nearly all of the weight can have small
/// values, as the first token of a prompt often does, and then the sums are
/// those of weights that f16 holds only this way.
const UP: f64 = 32768.0;

/// The kernel of `a` with buffers at the arena offsets `addr`.
pub fn kernel(addr: &[u64], a: &Attention) -> Result<Kernel, CgError> {
    let whole = a.batch * a.m.div_ceil(SIDE);
    // Each part of the columns of C has blocks of its own.
    let grid = whole * (a.n / a.part());
    if grid > MAX_GRID || a.m.max(a.keys) > i32::MAX as usize {
        return Err(CgError(format!(
            "an attention of {} x {} rows and {} keys is too large for one CUDA launch",
            a.batch, a.m, a.keys
        )));
    }
    let at = |m: &Matrix| (addr[m.buf.index()] + (m.offset * m.dtype.size()) as u64) as i64;
    let k: usize = a.parts.iter().map(|part| part.2).sum();
    // Words of a row of a tile: a pair of values each, and four more than
    // the 32 banks of shared memory or a multiple of them.
    let pad = |values: usize| (values / 2).next_multiple_of(32) + 4;
    let (row, col) = (pad(k), pad(SIDE));
    let mut offsets = Vec::new();
    let (mut queries, mut keys) = (String::new(), String::new());
    let mut first = 0;
    for (i, (q, key, k)) in a.parts.iter().enumerate() {
        offsets.extend([at(q), at(key)]);
        let (chunks, words) = (k / 8, first / 2);
        write!(
            queries,
            r#"
        q = (const float *)(A_ + q{i}) + p_ * {}L;
        FRUGL_UNROLL_ALL
        for (j = 0; j < {}; j++) {{
            unsigned r = r_ + j % 4 / 2 * 8;
            x[{first} / 2 + j] = r < {} ? q[(long)r * {} + j / 4 * 8 + 2 * l_ + j % 2] : 0.0f;
        }}"#,
            q.batch_stride,
            k / 2,
            a.m,
            q.ld,
        )
        .unwrap();
        write!(
            keys,
            r#"
            f = (const uint16_t *)(A_ + k{i}) + p_ * {}L;
            for (i = threadIdx.x; i < {}; i += 128) {{
                unsigned key = {SIDE} * b + i / {chunks};
                frugl_u4 y = {{0, 0, 0, 0}};
                if (key < n_)
                    y = frugl_load_u4(f + (long)key * {} + i % {chunks} * 8);
                tile_[i / {chunks} * {} + {} + i % {chunks}] = y;
            }}"#,
            key.batch_stride,
            SIDE * chunks,
            key.ld,
            row / 4,
            words / 4,
        )
        .unwrap();
        first += k;
    }
    offsets.push(at(&a.v));
    for m in &a.masks {
        offsets.push(addr[m.buf.index()] as i64 + m.offset as i64);
    }
    offsets.push(addr[a.limit.buf.index()] as i64 + 4 * a.limit.offset as i64);
    offsets.push(at(&a.c));
    let args: String = (0..a.parts.len())
        .map(|i| format!("long q{i}, long k{i}, "))
        .collect();
    let masks: String = (0..a.masks.len())
        .map(|i| format!("long m{i}_, "))
        .collect();
    // Bools that the masks are loaded in at once, if they lie so.
    let wide = a.masks.iter().all(|m| {
        let mut strides = m.strides[..a.rows.len()].iter();
        m.offset % 16 == 0 && strides.all(|s| s % 16 == 0 && *s >= 0)
    });
    // Keeps what every mask keeps.
    let mut load = String::new();
    for (i, m) in a.masks.iter().enumerate() {
        // Where the mask of row `e` of all batches starts.
        let mut row = String::from("0");
        for (j, (&n, &s)) in a.rows.iter().zip(&m.strides).enumerate() {
            let below: usize = a.rows[j + 1..].iter().product();
            if n > 1 && s != 0 {
                write!(row, " + e / {below} % {n} * {s}L").unwrap();
            }
        }
        let from = format!("A_ + m{i}_ + {row} + key");
        load += &match (wide, i) {
            (true, 0) => format!("y = frugl_load_u4((const uint16_t *)({from}));"),
            (true, _) => format!(
                "\n                    x = frugl_load_u4((const uint16_t *)({from}));\n                    \
                 y.x &= x.x, y.y &= x.y, y.z &= x.z, y.w &= x.w;"
            ),
            (false, 0) => format!("any = *({from});"),
            (false, _) => format!("\n                    any &= *({from});"),
        };
    }
    let (each, load) = match wide {
        true => (
            16,
            format!(
                "frugl_u4 y{};\n                    {load}\n                    \
                 ((frugl_u4 *)keep_)[i] = y;\n                    \
                 any = y.x | y.y | y.z | y.w;",
                if a.masks.len() > 1 { ", x" } else { "" }
            ),
        ),
        false => (
            1,
            format!("{load}\n                    ((uint8_t *)keep_)[i] = any;"),
        ),
    };
    let empty = match wide {
        true => "((frugl_u4 *)keep_)[i] = zero",
        false => "((uint8_t *)keep_)[i] = 0",
    };
    let (m, n, keys_) = (a.m, a.part(), a.keys);
    let mut w = String::new();
    write!(
        w,
        r#"(uint8_t *A_, {args}long v, {masks}long at_, long c_)
{{
    /* A tile of keys and then of values, the mask and whether it keeps any. */
    FRUGL_SHARED frugl_u4 tile_[{tile}];
    FRUGL_SHARED frugl_u4 keep_[{SIDE} * {SIDE} / 16];
    FRUGL_SHARED unsigned any_[2];
    const uint32_t *t_ = (const uint32_t *)tile_;
    const frugl_u4 zero = {{0, 0, 0, 0}};
    unsigned n_ = (unsigned)frugl_limit(*(const int32_t *)(A_ + at_), {keys_});
    unsigned g_ = threadIdx.x / 4 % 8, l_ = threadIdx.x % 4, b, i, j, s;
    /* The first column of C, the batch, the first row of the block and that
     * of the two rows of this thread. */
    unsigned d_ = blockIdx.x / {whole} * {n};
    long p_ = blockIdx.x % {whole} / {blocks};
    unsigned a_ = blockIdx.x % {blocks} * {SIDE}, r_ = a_ + threadIdx.x / 32 * 16 + g_;
    const float *q;
    const uint16_t *f;
    /* The queries in f32 and f16, scores, weights, weighed values, largest
     * magnitudes and scales, largest scores and sums of weights. */
    FRUGL_REGS(float, x, {half});
    FRUGL_REGS(uint32_t, q_, {quarter});
    FRUGL_REGS(float, s_, {SIDE} / 2);
    FRUGL_REGS(uint32_t, w_, {SIDE} / 4);
    FRUGL_REGS(float, o_, {n} / 2);
    FRUGL_REGS(float, h_, 6);
    FRUGL_REGS(float, u_, 6);
    FRUGL_REGS(float, z_, 6);
    FRUGL_PHASE(0) {{{queries}
        FRUGL_UNROLL_ALL
        for (i = 0; i < 2; i++) {{
            h_[i] = 0.0f;
            FRUGL_UNROLL_ALL
            for (j = 0; j < {half}; j++)
                if (j % 4 / 2 == i)
                    h_[i] = fabsf(x[j]) > h_[i] ? fabsf(x[j]) : h_[i];
            u_[4 + i] = -INFINITY;
            z_[4 + i] = 0.0f;
        }}
        FRUGL_UNROLL_ALL
        for (j = 0; j < {n} / 2; j++)
            o_[j] = 0.0f;
        any_[0] = any_[1] = 0;
    }}
    FRUGL_PHASE(1) {{
        FRUGL_UNROLL_ALL
        for (i = 0; i < 2; i++) {{
            float y = FRUGL_QUAD(h_, i, 1);
            h_[2 + i] = y > h_[i] ? y : h_[i];
        }}
    }}
    FRUGL_SYNC;
    FRUGL_PHASE(2) {{
        FRUGL_UNROLL_ALL
        for (i = 0; i < 2; i++) {{
            float y = FRUGL_QUAD(h_, 2 + i, 2);
            int up = frugl_cuda_up(frugl_bits(y > h_[2 + i] ? y : h_[2 + i]), 100);
            FRUGL_UNROLL_ALL
            for (j = 0; j < {quarter} / 2; j++)
                q_[2 * j + i] = frugl_cuda_pair(x[4 * j + 2 * i] * frugl_cuda_pow2(up),
                                                x[4 * j + 2 * i + 1] * frugl_cuda_pow2(up));
            h_[4 + i] = {scale} * frugl_cuda_pow2(-up);
        }}
    }}
    FRUGL_STEPS(b, 3, 8, (n_ + {SIDE} - 1) / {SIDE}) {{
        FRUGL_PHASE(3 + 8 * (int)b) {{
            unsigned kept = 0;
            for (i = threadIdx.x; i < {SIDE} * {SIDE} / {each}; i += 128) {{
                unsigned r = a_ + i / ({SIDE} / {each});
                unsigned key = {SIDE} * b + i % ({SIDE} / {each}) * {each}, any = 0;
                if (r < {m} && key < {keys_}) {{
                    long e = p_ * {m}L + r;
                    {load}
                }} else {{
                    {empty};
                }}
                kept |= any;
            }}
            if (kept)
                any_[b % 2] = b + 1;
        }}
        FRUGL_SYNC;
        /* The next step sets the other one, so all threads read the same. */
        if (any_[b % 2] != b + 1)
            continue;
        FRUGL_PHASE(4 + 8 * (int)b) {{{keys}
        }}
        FRUGL_SYNC;
        FRUGL_PHASE(5 + 8 * (int)b) {{
            u_[0] = u_[1] = -INFINITY;
            FRUGL_UNROLL_ALL
            for (j = 0; j < {SIDE} / 8; j++) {{
                FRUGL_UNROLL_ALL
                for (i = 0; i < 4; i++)
                    s_[4 * j + i] = 0.0f;
                FRUGL_UNROLL_ALL
                for (s = 0; s < {quarter} / 2; s++)
                    FRUGL_MMA(s_, 4 * j, q_, 2 * s, t_, 8 * j * {row} + 4 * s, {row});
                FRUGL_UNROLL_ALL
                for (i = 0; i < 4; i++) {{
                    unsigned key = 8 * j + 2 * l_ + i % 2;
                    unsigned r = threadIdx.x / 32 * 16 + g_ + i / 2 * 8;
                    float y = s_[4 * j + i] * h_[4 + i / 2];
                    if (!((const uint8_t *)keep_)[r * {SIDE} + key] || {SIDE} * b + key >= n_)
                        y = -INFINITY;
                    s_[4 * j + i] = y;
                    u_[i / 2] = y > u_[i / 2] ? y : u_[i / 2];
                }}
            }}
        }}
        FRUGL_PHASE(6 + 8 * (int)b) {{
            FRUGL_UNROLL_ALL
            for (i = 0; i < 2; i++) {{
                float y = FRUGL_QUAD(u_, i, 1);
                u_[2 + i] = y > u_[i] ? y : u_[i];
            }}
        }}
        FRUGL_PHASE(7 + 8 * (int)b) {{
            FRUGL_UNROLL_ALL
            for (i = 0; i < 2; i++) {{
                float y = FRUGL_QUAD(u_, 2 + i, 2), was = u_[4 + i], by;
                y = y > u_[2 + i] ? y : u_[2 + i];
                y = y > was ? y : was;
                /* Both are -INFINITY before the first key that is kept. */
                by = y == was ? 1.0f : expf(was - y);
                u_[4 + i] = y;
                z_[4 + i] = z_[4 + i] * by;
                z_[i] = 0.0f;
                FRUGL_UNROLL_ALL
                for (j = 0; j < {n} / 8; j++) {{
                    o_[4 * j + 2 * i] = o_[4 * j + 2 * i] * by;
                    o_[4 * j + 2 * i + 1] = o_[4 * j + 2 * i + 1] * by;
                }}
                FRUGL_UNROLL_ALL
                for (j = 0; j < {SIDE} / 8; j++) {{
                    float c = s_[4 * j + 2 * i], d = s_[4 * j + 2 * i + 1];
                    c = c == -INFINITY ? 0.0f : expf(c - y);
                    d = d == -INFINITY ? 0.0f : expf(d - y);
                    z_[i] = z_[i] + (c + d);
                    w_[2 * j + i] = frugl_cuda_pair({up} * c, {up} * d);
                }}
            }}
        }}
        FRUGL_PHASE(8 + 8 * (int)b) {{
            FRUGL_UNROLL_ALL
            for (i = 0; i < 2; i++)
                z_[2 + i] = z_[i] + FRUGL_QUAD(z_, i, 1);
        }}
        FRUGL_SYNC;
        FRUGL_PHASE(9 + 8 * (int)b) {{
            FRUGL_UNROLL_ALL
            for (i = 0; i < 2; i++)
                z_[4 + i] = z_[4 + i] + (z_[2 + i] + FRUGL_QUAD(z_, 2 + i, 2));
            /* Word j of row i holds value i of keys 2j and 2j + 1. */
            f = (const uint16_t *)(A_ + v) + p_ * {vs}L + d_;
            for (i = threadIdx.x; i < {SIDE} / 2 * {n} / 8; i += 128) {{
                unsigned key = {SIDE} * b + i / ({n} / 8) * 2, c = i % ({n} / 8) * 8;
                uint32_t *t = (uint32_t *)tile_ + c * {col} + i / ({n} / 8);
                frugl_u4 x = zero, y = zero;
                if (key < n_)
                    x = frugl_load_u4(f + (long)key * {vld} + c);
                if (key + 1 < n_)
                    y = frugl_load_u4(f + (long)(key + 1) * {vld} + c);
                t[0] = (x.x & 0xffffu) | y.x << 16;
                t[{col}] = x.x >> 16 | (y.x & 0xffff0000u);
                t[2 * {col}] = (x.y & 0xffffu) | y.y << 16;
                t[3 * {col}] = x.y >> 16 | (y.y & 0xffff0000u);
                t[4 * {col}] = (x.z & 0xffffu) | y.z << 16;
                t[5 * {col}] = x.z >> 16 | (y.z & 0xffff0000u);
                t[6 * {col}] = (x.w & 0xffffu) | y.w << 16;
                t[7 * {col}] = x.w >> 16 | (y.w & 0xffff0000u);
            }}
        }}
        FRUGL_SYNC;
        FRUGL_PHASE(10 + 8 * (int)b) {{
            FRUGL_UNROLL_ALL
            for (j = 0; j < {n} / 8; j++) {{
                FRUGL_UNROLL_ALL
                for (s = 0; s < {SIDE} / 8; s++)
                    FRUGL_MMA(o_, 4 * j, w_, 2 * s, t_, 8 * j * {col} + 4 * s, {col});
            }}
        }}
    }}
    FRUGL_PHASE({last}) {{
        float *c = (float *)(A_ + c_) + p_ * {cs}L + d_;
        FRUGL_UNROLL_ALL
        for (j = 0; j < {n} / 2; j++) {{
            unsigned r = r_ + j % 4 / 2 * 8;
            if (r < {m})
                c[(long)r * {cld} + j / 4 * 8 + 2 * l_ + j % 2] = o_[j] / ({up} * z_[4 + j % 4 / 2]);
        }}
    }}
}}
"#,
        tile = (SIDE * row).max(n * col) / 4,
        blocks = a.m.div_ceil(SIDE),
        half = k / 2,
        quarter = k / 4,
        up = literal(UP, DType::F32),
        scale = literal(a.scale as f64, DType::F32),
        vs = a.v.batch_stride,
        vld = a.v.ld,
        cs = a.c.batch_stride,
        cld = a.c.ld,
        last = 3 + 8 * a.keys.div_ceil(SIDE),
    )
    .unwrap();
    Ok(Kernel {
        text: w,
        offsets,
        grid,
        block: 128,
        phases: 4 + 8 * a.keys.div_ceil(SIDE),
    })
}
