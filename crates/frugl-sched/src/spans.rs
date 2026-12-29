//! The elements that a kernel uses of each buffer.

use crate::{Access, BufferId, Kernel, KernelBody, KernelProgram, Limit, Matrix};

/// Every buffer a kernel reads or writes, with the element range touched.
pub fn spans(p: &KernelProgram, k: &Kernel) -> Vec<(BufferId, (isize, isize))> {
    let mut v = Vec::new();
    match &k.body {
        KernelBody::Loop(l) => {
            for pass in &l.passes {
                let extents = [&l.outer[..], &pass.inner[..]].concat();
                for a in pass.accesses() {
                    v.push((a.buf, span(a, &extents, p.buffer(a.buf).elems)));
                }
                v.extend(pass.limit.iter().map(limit_span));
            }
        }
        KernelBody::Gemm(g) => {
            let (ar, ac) = if g.ta { (g.k, g.m) } else { (g.m, g.k) };
            let (br, bc) = if g.tb { (g.n, g.k) } else { (g.k, g.n) };
            // A batch of a GEMM with a pick may read any matrix of B.
            let picks = g.pick.map_or(g.batch, |i| i.bound);
            for (m, rows, cols, n) in [
                (&g.a, ar, ac, g.batch),
                (&g.b, br, bc, picks),
                (&g.c, g.m, g.n, g.batch),
            ] {
                v.push((m.buf, matrix_span(m, rows, cols, n)));
            }
            v.extend(g.limits().map(limit_span));
            if let Some(i) = &g.pick {
                let last = i.offset + (g.batch.max(1) - 1) * i.stride;
                v.push((i.buf, (i.offset as isize, last as isize + 1)));
            }
            v.extend(g.factors.map(|f| (f, (0, 2))));
        }
        KernelBody::Conv(c) => {
            let elems = c.elems();
            for ((b, at), n) in c.args.into_iter().zip(elems) {
                v.push((b, (at as isize, (at + n) as isize)));
            }
            v.push((c.out, (0, elems[2] as isize)));
            v.extend(c.room.map(|b| (b, (0, c.room_elems() as isize))));
        }
        KernelBody::Masked(a) => {
            let (reads, writes) = a.shapes();
            let all = a.reads.iter().zip(reads);
            let all = all.chain(a.writes.iter().map(|w| &w.0).zip(writes));
            v.extend(all.map(|(m, [n, rows, cols])| (m.buf, matrix_span(m, rows, cols, n))));
        }
        KernelBody::Fetch(_) | KernelBody::Attention(_) => {
            unreachable!("frugl_plan adds these to a scheduled step")
        }
    }
    v
}

/// The buffer that holds a limit, with the element range it is read from.
fn limit_span(l: &Limit) -> (BufferId, (isize, isize)) {
    (l.buf, (l.offset as isize, l.offset as isize + 1))
}

/// The element range `[lo, hi)` an access touches over loops of `extents`,
/// or the whole buffer of `elems` elements if it has a runtime index.
pub fn span(a: &Access, extents: &[usize], elems: usize) -> (isize, isize) {
    if a.index.is_some() {
        return (0, elems as isize);
    }
    if extents.contains(&0) {
        return (a.offset, a.offset);
    }
    let (mut lo, mut hi) = (a.offset, a.offset);
    for (&n, &s) in extents.iter().zip(&a.strides) {
        let d = s * (n as isize - 1);
        if d < 0 { lo += d } else { hi += d }
    }
    (lo, hi + 1)
}

fn matrix_span(m: &Matrix, rows: usize, cols: usize, batch: usize) -> (isize, isize) {
    if rows == 0 || cols == 0 || batch == 0 {
        return (m.offset as isize, m.offset as isize);
    }
    let last = (batch - 1) * m.batch_stride + (rows - 1) * m.ld + cols;
    (m.offset as isize, (m.offset + last) as isize)
}
