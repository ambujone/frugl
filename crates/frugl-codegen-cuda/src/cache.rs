//! The cache of [`frugl_sched::Cache`] in C. `frugl_cuda_keep` in
//! `frugl_cuda.h` brings to the GPU what a GEMM picks.

use frugl_sched::Cache;
use std::fmt::Write;

/// Declares `cache_`, or nothing without a cache.
pub fn tables(c: &Cache) -> String {
    let mut w = String::new();
    if c.tables.is_empty() {
        return w;
    }
    writeln!(
        w,
        "/* The tables in host memory whose matrices the GPU caches. */\nstatic const frugl_cuda_table cache_[] = {{"
    )
    .unwrap();
    for t in &c.tables {
        writeln!(
            w,
            "    {{{}, {}, {}, {}, {}, {}}},",
            t.from, t.from_scales, t.to, t.to_scales, t.codes, t.scales
        )
        .unwrap();
    }
    writeln!(w, "}};\n").unwrap();
    w
}

/// The call before kernel `i`, if it needs one.
pub fn call(c: &Cache, i: usize) -> Option<String> {
    let k = c.keep(i)?;
    Some(format!(
        "frugl_cuda_keep(m_, H_, cache_, {}, {}, {}, {}, {}, {}, {}, {}, {});",
        c.tables.len(),
        c.matrices,
        c.slots,
        k.at,
        k.stride,
        k.batch,
        k.first,
        k.bound,
        k.to
    ))
}
