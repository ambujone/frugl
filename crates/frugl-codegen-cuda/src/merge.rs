//! Merging of elementwise kernels, so that a step launches fewer kernels.
//! The Metal backend merges the same way.
//!
//! Consecutive kernels that run one GPU thread per iteration over the same
//! loop extents become one kernel whose passes are theirs, in order, with
//! every loop index outer. One thread then runs the same iteration of each
//! of them. That is only correct if no thread reads or overwrites an
//! element that another thread of the merged kernel writes, so wherever two
//! of the kernels touch the same arena bytes and one of them writes, both
//! must reach the same element on the same iteration. Each element then
//! goes through the same operations in the same order as before, which
//! gives the same bits. The AdamW update of a param, which computes its two
//! moments and then the param in three such kernels, becomes one.

use crate::{Launch, affine, launch};
use frugl_sched::{
    Access, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Pass, Reduction, Reg, Store,
};

/// The loads and stores of a kernel, with true for stores.
type Accesses<'k> = Vec<(&'k Access, bool)>;

/// `p` with each run of mergeable kernels merged into one.
pub fn merge(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let mut kernels: Vec<Kernel> = Vec::new();
    // Extents of the last merged kernel and the accesses of its parts.
    let mut open: Option<(Vec<usize>, Accesses)> = None;
    for k in &p.kernels {
        let Some((ext, accesses)) = elementwise(p, addr, k) else {
            open = None;
            kernels.push(k.clone());
            continue;
        };
        if let Some((open_ext, seen)) = &mut open
            && *open_ext == ext
            && accesses.iter().all(|&(b, b_store)| {
                seen.iter().all(|&(a, a_store)| {
                    !(a_store || b_store) || !overlap(p, addr, a, b) || same(p, addr, a, b)
                })
            })
        {
            let last = kernels.last_mut().unwrap();
            if let KernelBody::Loop(l) = &last.body
                && !l.passes[0].inner.is_empty()
            {
                *last = outermost(last, open_ext);
            }
            append(last, k);
            seen.extend(accesses);
            continue;
        }
        kernels.push(k.clone());
        open = Some((ext, accesses));
    }
    KernelProgram {
        kernels,
        ..p.clone()
    }
}

/// The extents and accesses of `k` if it runs one thread per iteration.
fn elementwise<'k>(
    p: &KernelProgram,
    addr: &[u64],
    k: &'k Kernel,
) -> Option<(Vec<usize>, Accesses<'k>)> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    if launch(p, addr, l) != Launch::Elementwise {
        return None;
    }
    let [pass] = &l.passes[..] else {
        unreachable!("an elementwise kernel has one pass")
    };
    let loads = pass.insts.iter().filter_map(|(_, i)| match i {
        Inst::Load(a) => Some((a, false)),
        _ => None,
    });
    let stores = pass.stores.iter().map(|s| (&s.access, true));
    let ext = [&l.outer[..], &pass.inner[..]].concat();
    Some((ext, loads.chain(stores).collect()))
}

fn overlap(p: &KernelProgram, addr: &[u64], a: &Access, b: &Access) -> bool {
    let range = |a: &Access| {
        let lo = addr[a.buf.index()];
        (lo, lo + p.buffer(a.buf).bytes())
    };
    let ((alo, ahi), (blo, bhi)) = (range(a), range(b));
    alo < bhi && blo < ahi
}

/// True if `a` and `b` reach the same element, of the same dtype, on every
/// iteration.
fn same(p: &KernelProgram, addr: &[u64], a: &Access, b: &Access) -> bool {
    a.index.is_none()
        && b.index.is_none()
        && p.buffer(a.buf).dtype == p.buffer(b.buf).dtype
        && affine(p, addr, a) == affine(p, addr, b)
}

/// Elementwise kernel `k` over `ext` with every loop index outer, which runs
/// the same way.
fn outermost(k: &Kernel, ext: &[usize]) -> Kernel {
    let KernelBody::Loop(l) = &k.body else {
        unreachable!()
    };
    let pass = Pass {
        inner: Vec::new(),
        limit: None,
        ..l.passes[0].clone()
    };
    Kernel {
        body: KernelBody::Loop(LoopNest {
            outer: ext.to_vec(),
            parallel: true,
            regs: l.regs.clone(),
            passes: vec![pass],
        }),
        nodes: k.nodes.clone(),
        label: k.label.clone(),
        origin: k.origin.clone(),
    }
}

/// Adds the pass of elementwise kernel `k` to `merged`, with its registers
/// renumbered after those of `merged`.
fn append(merged: &mut Kernel, k: &Kernel) {
    let (KernelBody::Loop(m), KernelBody::Loop(l)) = (&mut merged.body, &k.body) else {
        unreachable!()
    };
    let pass = renumber(&l.passes[0], m.regs.len() as u32);
    m.passes.push(Pass {
        inner: Vec::new(),
        limit: None,
        ..pass
    });
    m.regs.extend(&l.regs);
    merged.nodes.extend(&k.nodes);
    merged.label = format!("{} + {}", merged.label, k.label);
}

/// `pass` with `base` added to each of its registers.
pub(crate) fn renumber(pass: &Pass, base: u32) -> Pass {
    let r = |reg: &Reg| Reg(reg.0 + base);
    let access = |a: &Access| {
        let mut a = a.clone();
        if let Some(ix) = &mut a.index {
            ix.reg = r(&ix.reg);
        }
        a
    };
    let insts = pass.insts.iter().map(|(reg, i)| {
        let i = match i {
            Inst::Load(a) => Inst::Load(access(a)),
            Inst::Const(c) => Inst::Const(*c),
            Inst::Index(k) => Inst::Index(*k),
            Inst::Unary(op, x) => Inst::Unary(*op, r(x)),
            Inst::Binary(op, x, y) => Inst::Binary(*op, r(x), r(y)),
            Inst::Select(c, x, y) => Inst::Select(r(c), r(x), r(y)),
            Inst::Cast(x) => Inst::Cast(r(x)),
            Inst::Random {
                seed,
                run,
                step,
                strides,
            } => Inst::Random {
                seed: *seed,
                run: r(run),
                step: r(step),
                strides: strides.clone(),
            },
        };
        (r(reg), i)
    });
    let reductions = pass.reductions.iter().map(|red| Reduction {
        acc: r(&red.acc),
        value: r(&red.value),
        ..red.clone()
    });
    let stores = pass.stores.iter().map(|s| Store {
        access: access(&s.access),
        value: r(&s.value),
        accumulate: s.accumulate,
    });
    Pass {
        inner: pass.inner.clone(),
        limit: pass.limit,
        insts: insts.collect(),
        reductions: reductions.collect(),
        stores: stores.collect(),
    }
}
