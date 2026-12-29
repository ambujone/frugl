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
use frugl_sched::{BufferId, Inst, Iota, Kernel, KernelBody, KernelProgram, LoopNest, Reg};
use std::collections::HashMap;
use std::sync::Arc;

/// True if `l` touches the buffer of `io` only in loads that [`Iota::walks`]
/// folds, into registers of the type it stores.
fn folds(io: &Iota, l: &LoopNest) -> bool {
    let reg = if io.float { DType::F32 } else { DType::I32 };
    l.passes.iter().all(|pass| {
        let ext = [&l.outer[..], &pass.inner[..]].concat();
        pass.limit.is_none_or(|limit| limit.buf != io.buf)
            && pass.stores.iter().all(|s| s.access.buf != io.buf)
            && pass.insts.iter().all(|(r, i)| match i {
                Inst::Load(a) if a.buf == io.buf => {
                    l.regs[r.index()] == reg && io.walks(a, &ext).is_some()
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
                Inst::Load(a) if a.buf == io.buf => io.walks(a, &ext),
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
    let mut kernels: Vec<Option<Arc<Kernel>>> = p.kernels.iter().cloned().map(Some).collect();
    // The kernels that touch the buffer of each iota.
    let iotas = p.kernels.iter().filter_map(|k| Iota::of(p, k));
    let mut users: HashMap<BufferId, Vec<usize>> = iotas.map(|io| (io.buf, vec![])).collect();
    if users.is_empty() {
        return p.clone();
    }
    for (i, k) in p.kernels.iter().enumerate() {
        let mut used = [k.reads(), k.writes()].concat();
        used.sort_unstable();
        used.dedup();
        for b in used {
            users.entry(b).and_modify(|of| of.push(i));
        }
    }
    for (at, k) in p.kernels.iter().enumerate() {
        let Some(io) = Iota::of(p, k) else { continue };
        let others = users[&io.buf].iter().copied().filter(|j| *j != at);
        // A kernel before the iota would read what an earlier step left.
        let ok = others.clone().all(|j| match &p.kernels[j].body {
            KernelBody::Loop(_) => {
                let now = kernels[j].as_ref().map(|k| &k.body);
                j > at && matches!(now, Some(KernelBody::Loop(l)) if folds(&io, l))
            }
            KernelBody::Gemm(_)
            | KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => false,
        });
        if !ok {
            continue;
        }
        for j in others {
            if let Some(other) = &mut kernels[j]
                && let KernelBody::Loop(l) = &other.body
            {
                let body = KernelBody::Loop(folded(&io, l));
                Arc::make_mut(other).body = body;
            }
        }
        kernels[at] = None;
    }
    KernelProgram {
        kernels: kernels.into_iter().flatten().collect(),
        ..p.clone()
    }
}
