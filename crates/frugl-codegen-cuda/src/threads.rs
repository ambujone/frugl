//! Joining of kernels that run one thread per element.
//!
//! The mean of four streams adds up four values for each element in one
//! kernel and divides by four in the next. The thread that has the sum can
//! divide it. So a kernel of [`Launch::Threads`] and an elementwise one next
//! to each other over the same iterations become one kernel, whose threads
//! run the passes of both in order.
//!
//! No thread may touch what another one stores. Two accesses to the same
//! bytes are fine if both walk the threads in the same steps and everything
//! else about them moves by whole rounds of all threads: then each stays on
//! its own element of every round. Each element goes through the same
//! operations in the same order, so every result keeps its bits.

use crate::{Launch, kernel, launch};
use frugl_sched::{Access, Kernel, KernelBody, KernelProgram, LoopNest, Pass};

/// `p` with each run of kernels over the same threads joined into one.
pub fn threads(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let mut out: Vec<Kernel> = Vec::new();
    for k in &p.kernels {
        let both = (out.last()).and_then(|last| joined(p, addr, last, k));
        match both {
            Some(both) => *out.last_mut().unwrap() = both,
            None => out.push(k.clone()),
        }
    }
    KernelProgram {
        kernels: out,
        ..p.clone()
    }
}

/// `k` with all loops of an elementwise kernel outer, and whether it was one.
fn single(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Option<(LoopNest, bool)> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let each = match launch(p, addr, l) {
        Launch::Elementwise => true,
        Launch::Threads if l.parallel => false,
        _ => return None,
    };
    let limited = l.passes.iter().any(|pass| pass.limit.is_some());
    if kernel::reports(p, l) || limited {
        return None;
    }
    let mut l = l.clone();
    if each {
        l.outer.append(&mut l.passes[0].inner);
        l.parallel = true;
    }
    Some((l, each))
}

/// `a` and then `b` as one kernel.
fn joined(p: &KernelProgram, addr: &[u64], a: &Kernel, b: &Kernel) -> Option<Kernel> {
    let ((al, ae), (bl, be)) = (single(p, addr, a)?, single(p, addr, b)?);
    if ae && be || al.outer != bl.outer {
        return None;
    }
    let apart = |pa: &Pass, pb: &Pass| {
        let stores = |pass: &Pass, a: &Access| pass.stores.iter().any(|s| s.access == *a);
        pa.accesses().all(|x| {
            (pb.accesses()).all(|y| {
                !(stores(pa, x) || stores(pb, y))
                    || !p.overlap(addr, x, y)
                    || rounds(p, addr, &al.outer, x, y)
            })
        })
    };
    if !al
        .passes
        .iter()
        .all(|x| bl.passes.iter().all(|y| apart(x, y)))
    {
        return None;
    }
    let mut l = al.clone();
    let base = l.regs.len() as u32;
    l.passes
        .extend(bl.passes.iter().map(|pass| pass.renumbered(base)));
    l.regs.extend(&bl.regs);
    (launch(p, addr, &l) == Launch::Threads).then(|| Kernel {
        body: KernelBody::Loop(l),
        nodes: [&a.nodes[..], &b.nodes[..]].concat(),
        label: format!("{} + {}", a.label, b.label),
        origin: a.origin.clone(),
    })
}

/// True if each thread over `outer` stays on its own elements in both `x`
/// and `y`, which touch the same bytes.
fn rounds(p: &KernelProgram, addr: &[u64], outer: &[usize], x: &Access, y: &Access) -> bool {
    let d = p.buffer(x.buf).dtype;
    if x.index.is_some() || y.index.is_some() || d != p.buffer(y.buf).dtype || d.is_quantized() {
        return false;
    }
    let ((xo, xs), (yo, ys)) = (p.affine(addr, x), p.affine(addr, y));
    let r = outer.len();
    let mut round = d.size() as isize;
    let dense = outer.iter().zip(&xs).rev().all(|(&n, &s)| {
        let ok = s == round;
        round *= n as isize;
        ok
    });
    dense
        && xs[..r] == ys[..r]
        && (xo - yo) % round == 0
        && xs[r..].iter().chain(&ys[r..]).all(|s| s % round == 0)
}
