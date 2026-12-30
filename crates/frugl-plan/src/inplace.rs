//! In-place updates of params and optimizer state.

use frugl_sched::{Access, BufferId, Inst, Kernel, KernelBody, KernelProgram, Limit, Matrix};
use std::fmt;
use std::sync::Arc;

/// How many updates [`update_in_place`] made in place.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct InPlace {
    /// Updates now written straight into their persistent buffer.
    pub done: usize,
    /// All updates that are copied from a temp buffer at the end of the
    /// step, before the pass.
    pub total: usize,
}

/// The first line of a plan report, such as `param and optimizer state
/// updates: 84 of 140 written in place, 56 through a temporary buffer`.
impl fmt::Display for InPlace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "param and optimizer state updates: {} of {} written in place",
            self.done, self.total
        )?;
        if self.done < self.total {
            write!(f, ", {} through a temporary buffer", self.total - self.done)?;
        }
        Ok(())
    }
}

/// Writes the new values of params and optimizer state straight into their
/// persistent buffers where that is safe.
///
/// The scheduler computes each new value into a temp buffer `B` and copies
/// it into its range `R` of a persistent buffer `D` at the end of the step,
/// so that every kernel reads the old values. The copy can go when:
///
/// - `B` is not an output and one loop kernel `W` writes it, contiguously,
///   without accumulating and without runtime indices. GEMMs after `W` may
///   add to it,
/// - no kernel after `W`, other than the copy, reads or writes `R`, so
///   nothing needs the old values once `W` has run,
/// - `W` reads `R` only where it writes the same element in the same
///   iteration, as in `p = p - lr * u`, and in no pass after one that writes
///   `B`, as a pad does that stores its zeros first.
///
/// Then `W` stores into `R`, every read of `B` reads `R` instead, the copy
/// is removed and `B` is dropped from the program. Results are unchanged
/// and `B` no longer takes transient memory. A copy that stays moves up to
/// where nothing needs the old values any more.
pub fn update_in_place(p: &mut KernelProgram) -> InPlace {
    let mut res = InPlace::default();
    // The buffers that a copy reads or writes.
    let mut copied = vec![false; p.buffers.len()];
    for copy in (0..p.kernels.len()).filter_map(|c| copy_of(p, c)) {
        copied[copy.src.index()] = true;
        copied[copy.dst.index()] = true;
    }
    // The kernels that write each buffer and every access of each of these,
    // as kernel and element range. Kernels keep their index until the end,
    // when the removed copies go.
    let mut writers = vec![Vec::new(); p.buffers.len()];
    let mut touched = vec![Vec::new(); p.buffers.len()];
    for (k, kernel) in p.kernels.iter().enumerate() {
        let mut uses = false;
        kernel.each_read(|b| uses |= copied[b.index()]);
        kernel.each_write(|b| {
            uses |= copied[b.index()];
            let of = &mut writers[b.index()];
            if of.last() != Some(&k) {
                of.push(k);
            }
        });
        for (b, s) in uses.then(|| spans(p, kernel)).into_iter().flatten() {
            touched[b.index()].push((k, s));
        }
    }
    let mut output = vec![false; p.buffers.len()];
    for (_, b) in &p.outputs {
        output[b.index()] = true;
    }
    let mut removed = vec![false; p.kernels.len()];
    let mut dropped = Vec::new();
    for c in 0..p.kernels.len() {
        let Some(copy) = copy_of(p, c) else { continue };
        res.total += 1;
        if output[copy.src.index()] {
            continue;
        }
        let Some(w) = writer(p, c, &copy, &writers[copy.src.index()]) else {
            continue;
        };
        if !safe(p, w, c, &copy, &touched[copy.dst.index()], &removed) {
            continue;
        }
        // Only `src` changes buffer, so only the kernels that access it
        // touch more of `dst`.
        let mut users: Vec<usize> = touched[copy.src.index()].iter().map(|x| x.0).collect();
        users.dedup();
        retarget(p, &copy, &users);
        for &k in &users {
            let new = spans(p, &p.kernels[k])
                .into_iter()
                .filter(|x| x.0 == copy.dst);
            touched[copy.dst.index()].extend(new.map(|(_, s)| (k, s)));
        }
        removed[c] = true;
        dropped.push(copy.src);
        res.done += 1;
    }
    let mut k = 0;
    p.kernels.retain(|_| {
        k += 1;
        !removed[k - 1]
    });
    drop_buffers(p, &dropped);
    copy_early(p);
    res
}

/// Moves each copy that is left up to right after the last kernel that uses
/// the old values or makes the new ones, so that these take memory no longer.
fn copy_early(p: &mut KernelProgram) {
    let mut copied = vec![false; p.buffers.len()];
    let copies = (0..p.kernels.len()).map(|c| copy_of(p, c));
    let copies: Vec<Option<UpdateCopy>> = copies.collect();
    for b in copies.iter().flatten().flat_map(|c| [c.src, c.dst]) {
        copied[b.index()] = true;
    }
    if !copied.contains(&true) {
        return;
    }
    let mut touched = vec![Vec::new(); p.buffers.len()];
    let mut after = vec![Vec::new(); p.kernels.len()];
    let mut kernels = Vec::with_capacity(p.kernels.len());
    for (c, copy) in copies.iter().enumerate() {
        if let Some(copy) = copy {
            let r = copy.range();
            let old = touched[copy.dst.index()].iter();
            let old = old.filter(|(_, (lo, hi))| *lo < r.1 && r.0 < *hi);
            let new = touched[copy.src.index()].iter();
            if let Some(k) = old.chain(new).map(|x: &(usize, (isize, isize))| x.0).max() {
                after[k].push(c);
                for b in [copy.src, copy.dst] {
                    touched[b.index()].push((k, r));
                }
                continue;
            }
        }
        for (b, s) in spans(p, &p.kernels[c]) {
            if copied[b.index()] {
                touched[b.index()].push((c, s));
            }
        }
        after[c].push(c);
    }
    for c in after.into_iter().flatten() {
        kernels.push(p.kernels[c].clone());
    }
    p.kernels = kernels;
}

/// A kernel that copies all of temp buffer `src` into
/// `dst[shift..shift + elems]`, element for element.
struct UpdateCopy {
    src: BufferId,
    dst: BufferId,
    shift: isize,
    elems: usize,
}

impl UpdateCopy {
    fn range(&self) -> (isize, isize) {
        (self.shift, self.shift + self.elems as isize)
    }
}

fn copy_of(p: &KernelProgram, c: usize) -> Option<UpdateCopy> {
    let KernelBody::Loop(l) = &p.kernels[c].body else {
        return None;
    };
    let [pass] = &l.passes[..] else {
        return None;
    };
    let ([(r, Inst::Load(a))], [st]) = (&pass.insts[..], &pass.stores[..]) else {
        return None;
    };
    let (src, dst) = (p.buffer(a.buf), p.buffer(st.access.buf));
    let extents = [&l.outer[..], &pass.inner[..]].concat();
    let ok = st.value == *r
        && !st.accumulate
        && src.kind == frugl_sched::BufKind::Temp
        && dst.kind.is_persistent()
        && a.offset == 0
        && a.strides == st.access.strides
        && contiguous(a, &extents, src.elems)
        && st.access.index.is_none();
    ok.then_some(UpdateCopy {
        src: a.buf,
        dst: st.access.buf,
        shift: st.access.offset,
        elems: src.elems,
    })
}

/// True if `a` visits `elems` consecutive elements from its offset in
/// row-major order of `extents`, with no runtime index.
pub(crate) fn contiguous(a: &Access, extents: &[usize], elems: usize) -> bool {
    let mut want = 1isize;
    for (&n, &s) in extents.iter().zip(&a.strides).rev() {
        if n > 1 && s != want {
            return false;
        }
        want *= n as isize;
    }
    a.index.is_none() && want == elems as isize
}

/// The one loop kernel that writes `copy.src`, if it stores contiguously
/// without accumulating and all other writers are GEMMs between it and the
/// copy that add to what it stored.
/// `writers` are the kernels that write `copy.src`.
fn writer(p: &KernelProgram, c: usize, copy: &UpdateCopy, writers: &[usize]) -> Option<usize> {
    let mut ws = writers.iter().copied().filter(|&k| k != c);
    let w = ws.next()?;
    let adds = |k: usize| matches!(&p.kernels[k].body, KernelBody::Gemm(g) if g.beta == 1.0);
    if w > c || ws.any(|k| k > c || !adds(k)) {
        return None;
    }
    let KernelBody::Loop(l) = &p.kernels[w].body else {
        return None;
    };
    for pass in &l.passes {
        let extents = [&l.outer[..], &pass.inner[..]].concat();
        for st in pass.stores.iter().filter(|s| s.access.buf == copy.src) {
            if st.accumulate || !contiguous(&st.access, &extents, copy.elems) {
                return None;
            }
        }
    }
    Some(w)
}

/// Whether `W` may write the new values into `copy`'s range of the
/// persistent buffer. `touched` are the accesses of `copy.dst`, as kernel
/// and element range, and `removed` the kernels already removed.
fn safe(
    p: &KernelProgram,
    w: usize,
    c: usize,
    copy: &UpdateCopy,
    touched: &[(usize, (isize, isize))],
    removed: &[bool],
) -> bool {
    let r = copy.range();
    let overlaps = |(lo, hi): (isize, isize)| lo < r.1 && r.0 < hi;
    let later = |k: usize| k > w && k != c && !removed[k];
    if touched.iter().any(|&(k, s)| later(k) && overlaps(s)) {
        return false;
    }
    let KernelBody::Loop(l) = &p.kernels[w].body else {
        return false;
    };
    // Whether a pass before this one stores new values.
    let mut stored = false;
    for pass in &l.passes {
        let extents = [&l.outer[..], &pass.inner[..]].concat();
        let n = p.buffer(copy.dst).elems;
        if pass
            .stores
            .iter()
            .any(|s| s.access.buf == copy.dst && overlaps(span(&s.access, &extents, n)))
        {
            return false;
        }
        for (_, inst) in &pass.insts {
            let Inst::Load(a) = inst else { continue };
            if a.buf != copy.dst || !overlaps(span(a, &extents, n)) {
                continue;
            }
            // A read of the old value is safe only where the same
            // iteration then writes that element.
            let same = |s: &&frugl_sched::Store| {
                s.access.buf == copy.src
                    && a.index.is_none()
                    && a.strides == s.access.strides
                    && a.offset == s.access.offset + copy.shift
            };
            if stored || !pass.stores.iter().any(|s| same(&s)) {
                return false;
            }
        }
        stored |= pass.stores.iter().any(|s| s.access.buf == copy.src);
    }
    true
}

/// Every buffer a kernel reads or writes, with the element range touched.
pub(crate) fn spans(p: &KernelProgram, k: &Kernel) -> Vec<(BufferId, (isize, isize))> {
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
pub(crate) fn span(a: &Access, extents: &[usize], elems: usize) -> (isize, isize) {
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

/// Makes every access to `copy.src` in kernels `users` access `copy.dst`
/// at the shifted offset.
fn retarget(p: &mut KernelProgram, copy: &UpdateCopy, users: &[usize]) {
    let access = |a: &mut Access| {
        if a.buf == copy.src {
            a.buf = copy.dst;
            a.offset += copy.shift;
        }
    };
    let limit = |l: &mut Limit| {
        if l.buf == copy.src {
            l.buf = copy.dst;
            l.offset += copy.shift as usize;
        }
    };
    for &k in users {
        match &mut p.kernel_mut(k).body {
            KernelBody::Loop(l) => {
                l.passes
                    .iter_mut()
                    .flat_map(|p| p.accesses_mut())
                    .for_each(access);
                l.passes
                    .iter_mut()
                    .flat_map(|p| &mut p.limit)
                    .for_each(limit);
            }
            KernelBody::Gemm(g) => {
                for m in [&mut g.a, &mut g.b, &mut g.c] {
                    if m.buf == copy.src {
                        m.buf = copy.dst;
                        m.offset += copy.shift as usize;
                    }
                }
                (g.n_limit.iter_mut().chain(&mut g.k_limit)).for_each(limit);
                if let Some(i) = g.pick.as_mut().filter(|i| i.buf == copy.src) {
                    i.buf = copy.dst;
                    i.offset += copy.shift as usize;
                }
            }
            // It reads no param and no new value of one.
            KernelBody::Masked(_) => {}
            KernelBody::Fetch(_) | KernelBody::Attention(_) => {
                unreachable!("frugl_plan adds these to a scheduled step")
            }
            KernelBody::Conv(c) => {
                for (b, at) in c.args.iter_mut().filter(|a| a.0 == copy.src) {
                    (*b, *at) = (copy.dst, *at + copy.shift as usize);
                }
            }
        }
    }
}

/// Removes buffers that nothing accesses any more and renumbers the rest.
fn drop_buffers(p: &mut KernelProgram, dropped: &[BufferId]) {
    if dropped.is_empty() {
        return;
    }
    let mut keep = vec![true; p.buffers.len()];
    for b in dropped {
        keep[b.index()] = false;
    }
    let mut new = Vec::with_capacity(keep.len());
    let mut next = 0u32;
    for &k in &keep {
        new.push(BufferId(next));
        next += k as u32;
    }
    let map = |b: &mut BufferId| {
        debug_assert!(keep[b.index()], "{b} is still used");
        *b = new[b.index()];
    };
    for k in p.kernels.iter_mut().chain(&mut p.refresh) {
        match &mut Arc::make_mut(k).body {
            KernelBody::Loop(l) => {
                l.passes
                    .iter_mut()
                    .flat_map(|p| p.accesses_mut())
                    .for_each(|a| map(&mut a.buf));
                for l in l.passes.iter_mut().flat_map(|p| &mut p.limit) {
                    map(&mut l.buf);
                }
            }
            KernelBody::Gemm(g) => {
                for m in [&mut g.a, &mut g.b, &mut g.c] {
                    map(&mut m.buf);
                }
                for l in g.n_limit.iter_mut().chain(&mut g.k_limit) {
                    map(&mut l.buf);
                }
                if let Some(i) = &mut g.pick {
                    map(&mut i.buf);
                }
                if let Some(f) = &mut g.factors {
                    map(f);
                }
            }
            KernelBody::Conv(c) => c.buffers().for_each(map),
            KernelBody::Masked(a) => {
                let writes = a.writes.iter_mut().map(|(m, _)| m);
                (a.reads.iter_mut().chain(writes)).for_each(|m| map(&mut m.buf));
            }
            KernelBody::Fetch(_) | KernelBody::Attention(_) => {
                unreachable!("frugl_plan adds these to a scheduled step")
            }
        }
    }
    for b in p
        .inputs
        .iter_mut()
        .chain(&mut p.scalars)
        .chain(&mut p.persistent)
    {
        map(b);
    }
    for (_, b) in &mut p.outputs {
        map(b);
    }
    let mut i = 0;
    p.buffers.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}
