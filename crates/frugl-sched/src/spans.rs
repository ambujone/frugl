//! The elements that a kernel uses of each buffer.

use crate::layout::align;
use crate::{Access, BufferId, Kernel, KernelBody, KernelProgram, Limit, Matrix};
use std::ops::Range;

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

/// A part of a param on the disk that kernels read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DiskPart {
    /// The first and the last kernel that read it.
    pub at: usize,
    pub last: usize,
    pub buf: BufferId,
    /// Its elements, up to whole blocks of quantized values.
    pub elems: Range<usize>,
}

/// The parts of the params on the disk that the kernels of `p` read
/// themselves, such as one layer of a stack, in the order in which they are
/// read first. None of a program that [keeps
/// experts](KernelProgram::keeps_experts), whose kernels read the memory.
pub fn parts_on_disk(p: &KernelProgram) -> Vec<DiskPart> {
    if p.keeps_experts() {
        return Vec::new();
    }
    let disk = &p.host[p.host.len() - p.disk..];
    // The newest part of each param.
    let mut now: Vec<Option<usize>> = vec![None; disk.len()];
    let mut parts: Vec<DiskPart> = Vec::new();
    for (at, k) in p.kernels.iter().enumerate() {
        if !disk.iter().any(|&b| k.reads_from(b)) {
            continue;
        }
        let all = spans(p, k);
        for (&buf, now) in disk.iter().zip(&mut now) {
            let mine = || all.iter().filter(|s| s.0 == buf && s.1.0 < s.1.1);
            let (Some(first), Some(end)) = (
                mine().map(|s| s.1.0 as usize).min(),
                mine().map(|s| s.1.1 as usize).max(),
            ) else {
                continue;
            };
            let (block, elems) = (p.buffer(buf).dtype.block(), p.buffer(buf).elems);
            let elems = first / block * block..end.next_multiple_of(block).min(elems);
            match now.map(|i| &mut parts[i]) {
                Some(x) if x.elems.start <= elems.start && elems.end <= x.elems.end => x.last = at,
                _ => {
                    *now = Some(parts.len());
                    let last = at;
                    parts.push(DiskPart {
                        at,
                        last,
                        buf,
                        elems,
                    });
                }
            }
        }
    }
    parts
}

/// The bytes of `x`, a part of a param of `p`, that lie on the disk, from the
/// start of the param: those of its codes and of their scales, or of its values
/// and none. What [`KernelProgram::kept`] holds is not among them.
pub fn bytes_on_disk(p: &KernelProgram, x: &DiskPart) -> [Range<u64>; 2] {
    let b = p.buffer(x.buf);
    let (start, end) = (x.elems.start, x.elems.end);
    let all = match b.dtype.is_quantized() {
        true => {
            let scales = |n: usize| b.dtype.code_bytes(b.elems) + b.dtype.scale_bytes(n);
            [
                b.dtype.code_bytes(start)..b.dtype.code_bytes(end),
                scales(start)..scales(end),
            ]
        }
        false => [b.dtype.bytes(start)..b.dtype.bytes(end), 0..0],
    };
    let before = p.host.iter().take_while(|&&h| h != x.buf);
    let at: u64 = before.map(|&h| align(p.buffer(h).bytes())).sum();
    let kept = p.kept.saturating_sub(at);
    all.map(|r| r.start.max(kept).min(r.end)..r.end)
}

/// A part that comes into memory before kernel `at` or leaves it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Move {
    pub at: usize,
    /// Its place in the list of the parts.
    pub part: usize,
    pub comes: bool,
}

/// When `parts` come into memory and leave it, in order. A part comes when the
/// one before it is read first, so the disk works while the kernels between
/// them run. It leaves after the last kernel that reads it, which makes room
/// for others first.
pub fn moves(parts: &[DiskPart]) -> Vec<Move> {
    let mut moves = Vec::new();
    for (part, x) in parts.iter().enumerate() {
        let at = parts[part.saturating_sub(1)].at;
        moves.extend([
            Move {
                at,
                part,
                comes: true,
            },
            Move {
                at: x.last + 1,
                part,
                comes: false,
            },
        ]);
    }
    moves.sort_by_key(|m| (m.at, m.comes));
    moves
}

/// The most that `parts` take in memory at a time if one takes `bytes`.
pub fn most_in_memory(parts: &[DiskPart], bytes: impl Fn(&DiskPart) -> u64) -> u64 {
    let (mut now, mut most) = (0, 0);
    for m in moves(parts) {
        let b = bytes(&parts[m.part]);
        now = if m.comes { now + b } else { now - b };
        most = most.max(now);
    }
    most
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers of a weight that a step reads forward and backward, between
    /// an embedding and a head: only what is in use and the next part take
    /// memory.
    #[test]
    fn a_part_leaves_memory_after_its_last_kernel() {
        let part = |at, last, buf, n: usize| DiskPart {
            at,
            last,
            buf: BufferId(buf),
            elems: n * 100..(n + 1) * 100,
        };
        let parts = [
            part(1, 1, 0, 0),
            part(2, 4, 1, 0),
            part(5, 9, 1, 1),
            part(7, 8, 2, 0),
            part(10, 12, 1, 0),
        ];
        let seen: Vec<_> = (moves(&parts).iter())
            .map(|m| (m.at, m.part, m.comes))
            .collect();
        let want = [
            (1, 0, true),
            (1, 1, true),
            (2, 0, false),
            (2, 2, true),
            (5, 1, false),
            (5, 3, true),
            (7, 4, true),
            (9, 3, false),
            (10, 2, false),
            (13, 4, false),
        ];
        assert_eq!(seen, want);
        assert_eq!(most_in_memory(&parts, |x| x.elems.len() as u64), 300);
        assert_eq!(most_in_memory(&[], |_| 1), 0);
    }
}
