//! Products of a column and a row as loops, and stores that nothing reads.
//!
//! A GEMM with a k of 1 adds nothing up: each element of C is one product,
//! added to the zero that a sum starts with, so that none is a negative zero.
//! cuBLAS takes a call for it and stores C whole for the next kernel, which
//! adds it to a state of a linear attention, say. As a loop kernel it joins
//! that one, which then has the product in a register.

use crate::gemv;
use crate::kernel::indexed;
use frugl_ir::{BinaryOp, DType};
use frugl_sched::{
    Access, BufKind, BufferId, Gemm, Inst, KernelBody, KernelProgram, LoopNest, Matrix, Pass, Reg,
    Store,
};

/// `p` with each GEMM that cuBLAS would run for a k of 1 as a loop kernel.
pub fn outer(p: &KernelProgram) -> KernelProgram {
    let mut p = p.clone();
    for k in &mut p.kernels {
        if let KernelBody::Gemm(g) = &k.body
            && let Some(l) = product(g)
        {
            k.body = KernelBody::Loop(l);
        }
    }
    p
}

/// The loops that compute `g`, if they add nothing up.
fn product(g: &Gemm) -> Option<LoopNest> {
    let plain = g.pick.is_none() && g.factors.is_none() && g.limits().next().is_none();
    let floats = [&g.a, &g.b].iter().all(|m| m.dtype == DType::F32);
    if g.k != 1 || gemv::fits(g) || !plain || !floats || (g.alpha, g.beta) != (1.0, 0.0) {
        return None;
    }
    let at = |m: &Matrix, row: usize, col: usize| Access {
        buf: m.buf,
        offset: m.offset as isize,
        strides: [m.batch_stride, row, col].map(|s| s as isize).to_vec(),
        index: None,
    };
    let [a, b, ab, zero, c] = [0, 1, 2, 3, 4].map(Reg);
    let pass = Pass {
        insts: vec![
            (a, Inst::Load(at(&g.a, if g.ta { 1 } else { g.a.ld }, 0))),
            (b, Inst::Load(at(&g.b, 0, if g.tb { g.b.ld } else { 1 }))),
            (ab, Inst::Binary(BinaryOp::Mul, a, b)),
            (zero, Inst::Const(0.0)),
            (c, Inst::Binary(BinaryOp::Add, zero, ab)),
        ],
        stores: vec![Store {
            access: at(&g.c, g.c.ld, 1),
            value: c,
            accumulate: false,
            checked: false,
        }],
        ..Pass::default()
    };
    Some(LoopNest {
        outer: vec![g.batch, g.m, g.n],
        parallel: true,
        ordered: 0,
        regs: vec![DType::F32; 5],
        passes: vec![pass],
    })
}

/// Drops the stores to temps that no kernel of `p` reads, which are left
/// after a register holds the value for the kernel that did, and the kernels
/// that then do nothing. A pass that can report a bad index stays.
pub fn unread(p: &mut KernelProgram) {
    let mut read = vec![false; p.buffers.len()];
    for k in &p.kernels {
        k.reads().iter().for_each(|b| read[b.index()] = true);
    }
    p.outputs.iter().for_each(|(_, b)| read[b.index()] = true);
    let dead = |b: BufferId| !read[b.index()] && p.buffers[b.index()].kind == BufKind::Temp;
    p.kernels.retain_mut(|k| {
        let KernelBody::Loop(l) = &mut k.body else {
            return true;
        };
        for pass in &mut l.passes {
            pass.stores
                .retain(|s| s.checked || s.access.index.is_some() || !dead(s.access.buf));
        }
        let works = |pass: &Pass| !pass.stores.is_empty() || indexed(pass);
        if !l.passes.iter().any(works) {
            return false;
        }
        // A later pass can read what one adds up.
        l.passes
            .retain(|pass| works(pass) || !pass.reductions.is_empty());
        true
    });
}
