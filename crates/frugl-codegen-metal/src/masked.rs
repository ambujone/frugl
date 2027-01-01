//! Metal kernels of a [`Masked`] attention, forward and backward.
//!
//! One threadgroup has [`SIDE`] queries, or for the gradients of the keys
//! and the values as many keys. Each of those threads keeps one row. It
//! walks the tiles of the other side, goes past the tiles that the mask
//! empties and never writes a score. The first pass of a query finds the
//! largest score that the mask keeps. The second pass sums the
//! exponentials and the weighed values. The backward pass computes each
//! weight again from the query, the key and the log of that sum.
//!
//! Each thread adds in the order of the keys, or of the queries, so a run
//! gives the same bits each time. The queries, keys and values are in f32
//! on this target. A shape that this kernel does not take runs as C.

use frugl_codegen_c::expr::literal;
use frugl_ir::DType;
use frugl_sched::{Masked, Matrix, Part, SIDE};
use std::fmt::Write;

const ARGS: &str = "device uint8_t *A_ [[buffer(0)]], constant long *o_ [[buffer(1)]]";

/// The kernel of `a` with buffers at the arena offsets `addr`, or `None` if
/// the kernel does not take this shape.
pub fn kernel(addr: &[u64], a: &Masked) -> Option<(String, Vec<i64>)> {
    if !fits(a) {
        return None;
    }
    let (rows, across) = match a.part {
        Part::Keys => (a.keys, a.m),
        _ => (a.m, a.keys),
    };
    let groups = a.batch.checked_mul(rows / SIDE)?;
    if groups > u32::MAX as usize {
        return None;
    }
    let matrices: Vec<&Matrix> = a
        .reads
        .iter()
        .chain(a.writes.iter().map(|w| &w.0))
        .collect();
    let offsets = matrices.iter().map(|m| offset(addr, m)).collect();
    let mut matrix = String::from("0");
    for (i, &(n, moves)) in a.batches.iter().enumerate() {
        let below: usize = a.batches[i + 1..].iter().map(|b| b.0).product();
        if n > 1 && moves != 0 {
            write!(matrix, " + p_ / {below}u % {n}u * {moves}u").unwrap();
        }
    }
    let scale = literal(a.scale as f64, DType::F32);
    let mut w = String::new();
    writeln!(
        w,
        "({ARGS},
    uint g_ [[threadgroup_position_in_grid]],
    uint t_ [[thread_index_in_threadgroup]])
{{
    uint p_ = g_ / {}u, tile_ = g_ % {}u;
    uint w_ = {matrix};
    if (t_ >= {SIDE}u)
        return;",
        rows / SIDE,
        rows / SIDE,
    )
    .unwrap();
    ptrs(&mut w, a);
    match a.part {
        Part::Values => values(&mut w, a, &scale, across),
        Part::Queries => queries(&mut w, a, &scale, across),
        Part::Keys => keys(&mut w, a, &scale, across),
    }
    writeln!(w, "}}").unwrap();
    Some((w, offsets))
}

/// Whether this kernel takes `a`: tiles of [`SIDE`], rows of at most 64
/// values, operands in f32 or f16, and a grid that one dispatch can hold.
pub fn fits(a: &Masked) -> bool {
    let half_or_f32 = |m: &Matrix| matches!(m.dtype, DType::F32 | DType::F16);
    let (reads, writes) = match a.part {
        Part::Values => (5, 2),
        Part::Queries | Part::Keys => (8, 2),
    };
    let rows = match a.part {
        Part::Keys => a.keys,
        _ => a.m,
    };
    a.reads.len() == reads
        && a.writes.len() == writes
        && a.m.is_multiple_of(SIDE)
        && a.keys.is_multiple_of(SIDE)
        && a.m > 0
        && a.keys > 0
        && a.k > 0
        && a.n > 0
        && a.k <= 64
        && a.n <= 64
        && a.batch > 0
        && a.batch
            .checked_mul(rows / SIDE)
            .is_some_and(|g| g <= u32::MAX as usize)
        && a.reads.iter().skip(2).take(3).all(half_or_f32)
        && a.reads[0].dtype == DType::Bool
        && a.reads[1].dtype == DType::F32
}

fn offset(addr: &[u64], m: &Matrix) -> i64 {
    (addr[m.buf.index()] + (m.offset * m.dtype.size()) as u64) as i64
}

fn ptrs(w: &mut String, a: &Masked) {
    let names: &[&str] = match a.part {
        Part::Values => &["mask", "any", "q", "k", "v", "to", "logs"],
        Part::Queries => &[
            "mask", "any", "q", "k", "v", "logs", "out", "grad", "dq", "sums",
        ],
        Part::Keys => &[
            "mask", "any", "q", "k", "v", "logs", "sums", "grad", "dk", "dv",
        ],
    };
    let matrices = a.reads.iter().chain(a.writes.iter().map(|x| &x.0));
    for (i, (name, m)) in names.iter().zip(matrices).enumerate() {
        let written = i >= a.reads.len();
        let q = if written { "device " } else { "device const " };
        let ty = match m.dtype {
            DType::F16 => "uint16_t",
            DType::Bool => "uint8_t",
            _ => "float",
        };
        writeln!(w, "    {q}{ty} *{name}_ = ({q}{ty} *)(A_ + o_[{i}]);").unwrap();
    }
}

fn load(m: &Matrix, name: &str, at: &str) -> String {
    match m.dtype {
        DType::F16 => format!("frugl_f16_load({name}_[{at}])"),
        _ => format!("{name}_[{at}]"),
    }
}

fn at(m: &Matrix, batch: &str, row: &str, col: &str) -> String {
    format!(
        "{batch} * {} + ({row}) * {} + ({col})",
        m.batch_stride, m.ld
    )
}

fn values(w: &mut String, a: &Masked, scale: &str, across: usize) {
    let Masked { m, k, n, keys, .. } = *a;
    let q = &a.reads[2];
    let key = &a.reads[3];
    let v = &a.reads[4];
    let (o, logs) = (&a.writes[0].0, &a.writes[1].0);
    writeln!(
        w,
        "    uint i_ = tile_ * {SIDE}u + t_;
    float qv[{k}], ov[{n}], top = -INFINITY, sum = 0.0f;
    for (uint j = 0; j < {k}u; j++)
        qv[j] = {q_load};
    for (uint j = 0; j < {n}u; j++)
        ov[j] = 0.0f;
    for (uint tile = 0; tile < {tiles}u; tile++) {{
        if (any_[(w_ * {high}u + tile_) * {wide}u + tile] == 0.0f)
            continue;
        for (uint t = 0; t < {SIDE}u; t++) {{
            uint key = tile * {SIDE}u + t;
            if (!mask_[{mask}])
                continue;
            float s = 0.0f;
            for (uint j = 0; j < {k}u; j++)
                s = s + qv[j] * {k_load};
            s = s * {scale};
            top = s > top ? s : top;
        }}
    }}
    if (top == -INFINITY) {{
        for (uint j = 0; j < {n}u; j++) {{
            device float *d = to_ + {o_at};
            *d = {o_add}0.0f;
        }}
        logs_[{logs}] = -INFINITY;
        return;
    }}
    for (uint tile = 0; tile < {tiles}u; tile++) {{
        if (any_[(w_ * {high}u + tile_) * {wide}u + tile] == 0.0f)
            continue;
        for (uint t = 0; t < {SIDE}u; t++) {{
            uint key = tile * {SIDE}u + t;
            if (!mask_[{mask}])
                continue;
            float s = 0.0f;
            for (uint j = 0; j < {k}u; j++)
                s = s + qv[j] * {k_load};
            float p = expf(s * {scale} - top);
            sum = sum + p;
            for (uint j = 0; j < {n}u; j++)
                ov[j] = ov[j] + p * {v_load};
        }}
    }}
    for (uint j = 0; j < {n}u; j++) {{
        device float *d = to_ + {o_at};
        *d = {o_add}ov[j] / sum;
    }}
    logs_[{logs}] = top + logf(sum);",
        q_load = load(q, "q", &at(q, "p_", "i_", "j")),
        k_load = load(key, "k", &at(key, "p_", "key", "j")),
        v_load = load(v, "v", &at(v, "p_", "key", "j")),
        mask = at(&a.reads[0], "w_", "i_", "key"),
        o_at = at(o, "p_", "i_", "j"),
        o_add = if a.writes[0].1 { "*d + " } else { "" },
        logs = at(logs, "p_", "i_", "0"),
        tiles = across / SIDE,
        high = m / SIDE,
        wide = keys / SIDE,
    )
    .unwrap();
}

fn queries(w: &mut String, a: &Masked, scale: &str, across: usize) {
    let Masked { m, k, n, keys, .. } = *a;
    let q = &a.reads[2];
    let key = &a.reads[3];
    let v = &a.reads[4];
    let logs = &a.reads[5];
    let o = &a.reads[6];
    let g = &a.reads[7];
    let dq = &a.writes[0].0;
    let sums = &a.writes[1].0;
    writeln!(
        w,
        "    uint i_ = tile_ * {SIDE}u + t_;
    float qv[{k}], gv[{n}], dqv[{k}], go = 0.0f;
    float L = logs_[{log}];
    for (uint j = 0; j < {k}u; j++) {{
        qv[j] = {q_load};
        dqv[j] = 0.0f;
    }}
    for (uint j = 0; j < {n}u; j++) {{
        gv[j] = grad_[{g_at}];
        go = go + gv[j] * out_[{o_at}];
    }}
    for (uint tile = 0; tile < {tiles}u; tile++) {{
        if (any_[(w_ * {high}u + tile_) * {wide}u + tile] == 0.0f)
            continue;
        for (uint t = 0; t < {SIDE}u; t++) {{
            uint key = tile * {SIDE}u + t;
            if (!mask_[{mask}])
                continue;
            float s = 0.0f, gvdot = 0.0f;
            for (uint j = 0; j < {k}u; j++)
                s = s + qv[j] * {k_load};
            for (uint j = 0; j < {n}u; j++)
                gvdot = gvdot + gv[j] * {v_load};
            float p = expf(s * {scale} - L);
            float ds = p * (gvdot - go) * {scale};
            for (uint j = 0; j < {k}u; j++)
                dqv[j] = dqv[j] + ds * {k_load};
        }}
    }}
    for (uint j = 0; j < {k}u; j++) {{
        device float *d = dq_ + {dq_at};
        *d = {dq_add}dqv[j];
    }}
    sums_[{sum0}] = go;
    sums_[{sum1}] = 1.0f;",
        q_load = load(q, "q", &at(q, "p_", "i_", "j")),
        k_load = load(key, "k", &at(key, "p_", "key", "j")),
        v_load = load(v, "v", &at(v, "p_", "key", "j")),
        mask = at(&a.reads[0], "w_", "i_", "key"),
        log = at(logs, "p_", "i_", "0"),
        g_at = at(g, "p_", "i_", "j"),
        o_at = at(o, "p_", "i_", "j"),
        dq_at = at(dq, "p_", "i_", "j"),
        dq_add = if a.writes[0].1 { "*d + " } else { "" },
        sum0 = at(sums, "p_", "i_", "0"),
        sum1 = at(sums, "p_", "i_", "1"),
        tiles = across / SIDE,
        high = m / SIDE,
        wide = keys / SIDE,
    )
    .unwrap();
}

fn keys(w: &mut String, a: &Masked, scale: &str, across: usize) {
    let Masked { m, k, n, keys, .. } = *a;
    let q = &a.reads[2];
    let key = &a.reads[3];
    let v = &a.reads[4];
    let logs = &a.reads[5];
    let sums = &a.reads[6];
    let g = &a.reads[7];
    let dk = &a.writes[0].0;
    let dv = &a.writes[1].0;
    writeln!(
        w,
        "    uint key_ = tile_ * {SIDE}u + t_;
    float kv[{k}], vv[{n}], dkv[{k}], dvv[{n}];
    for (uint j = 0; j < {k}u; j++) {{
        kv[j] = {k_load};
        dkv[j] = 0.0f;
    }}
    for (uint j = 0; j < {n}u; j++) {{
        vv[j] = {v_load};
        dvv[j] = 0.0f;
    }}
    for (uint tile = 0; tile < {tiles}u; tile++) {{
        if (any_[(w_ * {high}u + tile) * {wide}u + tile_] == 0.0f)
            continue;
        for (uint t = 0; t < {SIDE}u; t++) {{
            uint i = tile * {SIDE}u + t;
            if (!mask_[{mask}])
                continue;
            float s = 0.0f, gvdot = 0.0f;
            for (uint j = 0; j < {k}u; j++)
                s = s + {q_load} * kv[j];
            for (uint j = 0; j < {n}u; j++)
                gvdot = gvdot + grad_[{g_at}] * vv[j];
            float L = logs_[{log}];
            float go = sums_[{sum}];
            float p = expf(s * {scale} - L);
            float ds = p * (gvdot - go) * {scale};
            for (uint j = 0; j < {n}u; j++)
                dvv[j] = dvv[j] + p * grad_[{g_at}];
            for (uint j = 0; j < {k}u; j++)
                dkv[j] = dkv[j] + ds * {q_load};
        }}
    }}
    for (uint j = 0; j < {k}u; j++) {{
        device float *d = dk_ + {dk_at};
        *d = {dk_add}dkv[j];
    }}
    for (uint j = 0; j < {n}u; j++) {{
        device float *d = dv_ + {dv_at};
        *d = {dv_add}dvv[j];
    }}",
        q_load = load(q, "q", &at(q, "p_", "i", "j")),
        k_load = load(key, "k", &at(key, "p_", "key_", "j")),
        v_load = load(v, "v", &at(v, "p_", "key_", "j")),
        mask = at(&a.reads[0], "w_", "i", "key_"),
        log = at(logs, "p_", "i", "0"),
        sum = at(sums, "p_", "i", "0"),
        g_at = at(g, "p_", "i", "j"),
        dk_at = at(dk, "p_", "key_", "j"),
        dv_at = at(dv, "p_", "key_", "j"),
        dk_add = if a.writes[0].1 { "*d + " } else { "" },
        dv_add = if a.writes[1].1 { "*d + " } else { "" },
        tiles = across / SIDE,
        high = m / SIDE,
        wide = keys / SIDE,
    )
    .unwrap();
}
