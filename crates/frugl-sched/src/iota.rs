//! Kernels that store each element's index along one axis.

use crate::{Access, BufKind, BufferId, Inst, Kernel, KernelBody, KernelProgram};
use frugl_ir::DType;

/// What an iota kernel stores: element `e` of `buf` holds
/// `e / below % extent`, as f32 if `float`.
pub struct Iota {
    pub buf: BufferId,
    below: usize,
    extent: usize,
    pub float: bool,
}

impl Iota {
    /// `k` as an iota, if it is a kernel that only fills a temp buffer with
    /// the index along one axis.
    pub fn of(p: &KernelProgram, k: &Kernel) -> Option<Iota> {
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
    /// of its buffer reads: the only loop that moves along the axis,
    /// one element a step, while the others move by whole runs of the axis.
    pub fn walks(&self, a: &Access, ext: &[usize]) -> Option<usize> {
        let run = (self.below * self.extent) as isize;
        if a.index.is_some() || a.offset < 0 || a.offset % run != 0 {
            return None;
        }
        let mut along = None;
        for (j, (&e, &s)) in ext.iter().zip(&a.strides).enumerate() {
            if e == 1 || (s >= 0 && s % run == 0) {
                continue;
            }
            if s != self.below as isize || e > self.extent || along.is_some() {
                return None;
            }
            along = Some(j);
        }
        along
    }
}
