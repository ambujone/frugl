//! Joining of passes over the same elements into one loop.
//!
//! Kernels that run as one keep a pass for each kernel that they were, and
//! a pass reads from memory what the pass before it has just stored there.
//! If each iteration of both passes touches the same elements, one loop can
//! run both. Its iterations keep the stored value in a register, load each
//! element once and need no wait between the two. The gelu of a layer read
//! its input five times, and the threads of a norm waited for each other 13
//! times.
//!
//! Each element goes through the same operations in the same order as
//! before, and a reduction adds the same values in the same order, so the
//! step gets the same bits.

use crate::one_to_one;
use frugl_sched::{Access, Inst, KernelProgram, LoopNest, Pass, Reg, compute_dtype};

/// `l` with each run of passes that one loop can run as one pass.
pub fn passes(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> LoopNest {
    let mut out: Vec<Pass> = Vec::new();
    for pass in &l.passes {
        let pass = single(l, pass);
        match out
            .last()
            .and_then(|before| joined(p, addr, l, before, &pass))
        {
            Some(both) => *out.last_mut().unwrap() = both,
            None => out.push(pass),
        }
    }
    out.iter_mut().for_each(|pass| once(l, pass));
    LoopNest {
        passes: out,
        ..l.clone()
    }
}

/// `pass` without inner loops if they run it once. A limit can stop it before
/// that.
fn single(l: &LoopNest, pass: &Pass) -> Pass {
    let outer = l.outer.len();
    let counts = |i: &Inst| match i {
        Inst::Index(k) => *k >= outer,
        Inst::Random { .. } => true,
        _ => false,
    };
    let mut pass = pass.clone();
    let once = pass.limit.is_none() && pass.inner.iter().product::<usize>() == 1;
    if once && !pass.insts.iter().any(|(_, i)| counts(i)) {
        pass.inner.clear();
        pass.accesses_mut().for_each(|a| a.strides.truncate(outer));
    }
    pass
}

/// Pass `a` followed by pass `b` in one loop, if no iteration of it touches
/// what another one stores and `b` needs no reduction of `a`.
fn joined(p: &KernelProgram, addr: &[u64], l: &LoopNest, a: &Pass, b: &Pass) -> Option<Pass> {
    let each = |x: &Access| one_to_one(&x.strides[l.outer.len()..], &a.inner);
    let plain = |pass: &Pass| {
        pass.limit.is_none() && pass.stores.iter().all(|s| !s.accumulate && each(&s.access))
    };
    if l.ordered > 0 || a.inner != b.inner || !plain(a) || !plain(b) {
        return None;
    }
    let bytes = |x: &Access| {
        let at = addr[x.buf.index()];
        (at, at + p.buffer(x.buf).bytes())
    };
    let apart = |x: &Access, y: &Access| {
        let ((lo, hi), (ylo, yhi)) = (bytes(x), bytes(y));
        hi <= ylo || yhi <= lo
    };
    // True if both reach the same element, which a register holds with the
    // bits that memory does.
    let same = |x: &Access, y: &Access| {
        let (d, e) = (p.buffer(x.buf).dtype, p.buffer(y.buf).dtype);
        let direct = x.index.is_none() && y.index.is_none();
        direct && d == e && compute_dtype(d) == Some(d) && p.affine(addr, x) == p.affine(addr, y)
    };
    let ty = |r: Reg| l.regs[r.index()];
    let mut both = a.clone();
    let mut known: Vec<(Reg, Reg)> = Vec::new();
    let mut rest = b.clone();
    rest.insts.retain(|(r, inst)| {
        let stored = match inst {
            Inst::Load(x) => a
                .stores
                .iter()
                .find(|s| same(x, &s.access) && ty(*r) == ty(s.value)),
            _ => None,
        };
        known.extend(stored.map(|s| (*r, s.value)));
        stored.is_none()
    });
    let meet = |x: &Access, y: &Access| apart(x, y) || same(x, y);
    let loads = rest.insts.iter().all(|(_, i)| match i {
        Inst::Load(x) => a.stores.iter().all(|s| apart(x, &s.access)),
        _ => true,
    });
    let stores = (rest.stores.iter()).all(|s| a.accesses().all(|x| meet(x, &s.access)));
    let acc = |r: Reg| a.reductions.iter().any(|red| red.acc == r);
    let waits = rest.mapped(|r| if acc(r) { Reg(u32::MAX) } else { r }) != rest;
    if !loads || !stores || waits {
        return None;
    }
    let rest = rest.mapped(|r| known.iter().find(|k| k.0 == r).map_or(r, |k| k.1));
    both.stores
        .retain(|x| !rest.stores.iter().any(|s| same(&x.access, &s.access)));
    both.insts.extend(rest.insts);
    both.reductions.extend(rest.reductions);
    both.stores.extend(rest.stores);
    Some(both)
}

/// Computes each value of `pass` once. Its stores come after all its loads.
fn once(l: &LoopNest, pass: &mut Pass) {
    // Two casts of a value can differ only in the type of their registers,
    // and 0.0 == -0.0.
    let equal = |(r, a): &(Reg, Inst), (q, b): &(Reg, Inst)| {
        let bits = match (a, b) {
            (Inst::Const(x), Inst::Const(y)) => x.to_bits() == y.to_bits(),
            _ => a == b,
        };
        bits && l.regs[r.index()] == l.regs[q.index()]
    };
    let mut i = 0;
    while i < pass.insts.len() {
        let (before, rest) = pass.insts.split_at(i);
        match before.iter().find(|x| equal(x, &rest[0])) {
            Some(&(first, _)) => {
                let (r, _) = pass.insts.remove(i);
                *pass = pass.mapped(|x| if x == r { first } else { x });
            }
            None => i += 1,
        }
    }
}
