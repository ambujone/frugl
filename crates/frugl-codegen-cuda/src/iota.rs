//! Folding of iotas into the kernels that read them, so that a step
//! launches fewer kernels and reads less memory.
//!
//! An iota is a kernel that stores each element's index along one axis in
//! a buffer of its own. The mask of attention over a KV cache compares one
//! with the position, so a model that generates a token at a time fills a
//! buffer as long as its context in every layer and reads it back in the
//! softmax. A kernel that loads an element of such a buffer can take the
//! value from its own loop index instead, if the load walks the axis with
//! one loop and its other loops leave the index along the axis as it is.
//! When every reader of the buffer does, the iota is not run. The values
//! are small integers, exact in i32 and in f32, so every result keeps its
//! bits.

use frugl_ir::DType;
use frugl_sched::{
    Access, BufKind, BufferId, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Reg,
};

/// What an iota kernel stores: element `e` of `buf` holds
/// `e / below % extent`, as f32 if `float`.
struct Iota {
    buf: BufferId,
    below: usize,
    extent: usize,
    float: bool,
}

/// `k` as an iota, if it is a kernel that only fills a temp buffer with
/// the index along one axis.
fn iota(p: &KernelProgram, k: &Kernel) -> Option<Iota> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let [pass] = &l.passes[..] else {
        return None;
    };
    let [store] = &pass.stores[..] else {
        return None;
    };
    let ext = [&l.outer[..], &pass.inner[..]].concat();
    let (axis, float) = match &pass.insts[..] {
        [(r, Inst::Index(axis))] if store.value == *r => (*axis, false),
        [(r, Inst::Index(axis)), (c, Inst::Cast(x))] if x == r && store.value == *c => {
            (*axis, true)
        }
        _ => return None,
    };
    let b = p.buffer(store.access.buf);
    let stored = if float { DType::F32 } else { DType::I32 };
    // The store walks the whole buffer in order.
    let mut below = 1;
    let contiguous = ext.iter().zip(&store.access.strides).rev().all(|(&e, &s)| {
        let ok = e == 1 || s == below as isize;
        below *= e;
        ok
    });
    let ok = pass.reductions.is_empty()
        && pass.limit.is_none()
        && !store.accumulate
        && store.access.index.is_none()
        && store.access.offset == 0
        && contiguous
        && b.kind == BufKind::Temp
        && b.dtype == stored
        && b.elems == below
        && l.regs[store.value.index()] == stored
        && p.outputs.iter().all(|(_, o)| *o != store.access.buf);
    ok.then(|| Iota {
        buf: store.access.buf,
        below: ext[axis + 1..].iter().product(),
        extent: ext[axis],
        float,
    })
}

/// The loop of a kernel over `ext` whose index is the value that load `a`
/// of the buffer of `io` reads: the only loop that moves along the axis,
/// one element a step, while the others move by whole runs of the axis.
fn walks(io: &Iota, a: &Access, ext: &[usize]) -> Option<usize> {
    let run = (io.below * io.extent) as isize;
    if a.index.is_some() || a.offset < 0 || a.offset % run != 0 {
        return None;
    }
    let mut along = None;
    for (j, (&e, &s)) in ext.iter().zip(&a.strides).enumerate() {
        if e == 1 || (s >= 0 && s % run == 0) {
            continue;
        }
        if s != io.below as isize || e > io.extent || along.is_some() {
            return None;
        }
        along = Some(j);
    }
    along
}

/// True if `l` touches the buffer of `io` only in loads that [`walks`]
/// folds, into registers of the type it stores.
fn folds(io: &Iota, l: &LoopNest) -> bool {
    let reg = if io.float { DType::F32 } else { DType::I32 };
    l.passes.iter().all(|pass| {
        let ext = [&l.outer[..], &pass.inner[..]].concat();
        pass.limit.is_none_or(|limit| limit.buf != io.buf)
            && pass.stores.iter().all(|s| s.access.buf != io.buf)
            && pass.insts.iter().all(|(r, i)| match i {
                Inst::Load(a) if a.buf == io.buf => {
                    l.regs[r.index()] == reg && walks(io, a, &ext).is_some()
                }
                _ => true,
            })
    })
}

/// `l` with each load of the buffer of `io` replaced by its loop index.
fn folded(io: &Iota, l: &LoopNest) -> LoopNest {
    let mut l = l.clone();
    for pass in &mut l.passes {
        let ext = [&l.outer[..], &pass.inner[..]].concat();
        let mut insts = Vec::with_capacity(pass.insts.len());
        for (r, i) in pass.insts.drain(..) {
            let along = match &i {
                Inst::Load(a) if a.buf == io.buf => walks(io, a, &ext),
                _ => None,
            };
            match along {
                Some(j) if io.float => {
                    let index = Reg(l.regs.len() as u32);
                    l.regs.push(DType::I32);
                    insts.push((index, Inst::Index(j)));
                    insts.push((r, Inst::Cast(index)));
                }
                Some(j) => insts.push((r, Inst::Index(j))),
                None => insts.push((r, i)),
            }
        }
        pass.insts = insts;
    }
    l
}

/// `p` without the iotas that every reader can take from a loop index.
pub fn fold(p: &KernelProgram) -> KernelProgram {
    let mut kernels: Vec<Option<Kernel>> = p.kernels.iter().cloned().map(Some).collect();
    for (at, k) in p.kernels.iter().enumerate() {
        let Some(io) = iota(p, k) else { continue };
        // A kernel before the iota would read what an earlier step left.
        let ok = kernels.iter().enumerate().all(|(j, other)| {
            let Some(other) = other.as_ref().filter(|_| j != at) else {
                return true;
            };
            let touches = other.reads().contains(&io.buf) || other.writes().contains(&io.buf);
            match &other.body {
                _ if !touches => true,
                KernelBody::Loop(l) => j > at && folds(&io, l),
                KernelBody::Gemm(_) | KernelBody::Conv(_) | KernelBody::Fetch(_) => false,
            }
        });
        if !ok {
            continue;
        }
        for other in kernels.iter_mut().skip(at + 1).flatten() {
            if let KernelBody::Loop(l) = &other.body
                && other.reads().contains(&io.buf)
            {
                other.body = KernelBody::Loop(folded(&io, l));
            }
        }
        kernels[at] = None;
    }
    KernelProgram {
        kernels: kernels.into_iter().flatten().collect(),
        ..p.clone()
    }
}
