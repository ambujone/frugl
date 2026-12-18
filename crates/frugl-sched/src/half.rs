//! The f16 copies of activations that a CUDA training step keeps in the
//! arena.

use crate::{BufKind, Buffer, BufferId, Gemm, Half, KernelBody, KernelProgram};
use frugl_ir::DType;

/// The most rows of C of a GEMM that the CUDA backend runs as
/// matrix-vector products, which read A in f32.
pub const GEMV_ROWS: usize = 8;

/// True if cuBLAS multiplies `g` in f16 in a CUDA training step, with A
/// rounded to f16 once for the whole of it: B holds weights in f16, or in
/// bf16 or q4, which f16 holds, and the GEMM has one batch, more rows
/// than a matrix-vector product and no limit.
fn rounds_a(p: &KernelProgram, g: &Gemm) -> bool {
    let weights = p.buffer(g.b.buf).kind == BufKind::Param
        && matches!(g.b.dtype, DType::F16 | DType::BF16 | DType::Q4);
    weights
        && g.a.dtype == DType::F32
        && g.batch == 1
        && g.m > GEMV_ROWS
        && g.pick.is_none()
        && g.limits().next().is_none()
}

/// Gives every f32 temp that only GEMMs of [`rounds_a`] read, as their A,
/// one f16 copy in the arena (see [`Half`]). Each of them rounded the
/// temp to f16 in memory of the backend outside the arena. Now the first
/// stores the copy and a later one that reads the same part of the temp
/// with the same alpha and beta multiplies it. Any other stores it again.
/// The copy holds the bits that each GEMM made for itself, so the
/// results are the same bits. The planner places the copy like any temp:
/// it is live from its first GEMM to its last and the temp is free after
/// the last GEMM that stores.
///
/// A temp that a loop or a GEMM in f32 reads too stays as it is, since
/// they would read rounded values.
pub(crate) fn keep_halves(p: &mut KernelProgram) {
    let mut only: Vec<bool> = (p.buffers.iter())
        .map(|b| b.kind == BufKind::Temp && b.dtype == DType::F32)
        .collect();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); p.buffers.len()];
    let mut writers: Vec<Vec<usize>> = vec![Vec::new(); p.buffers.len()];
    for (i, k) in p.kernels.iter().enumerate() {
        for b in k.reads() {
            let rounds = matches!(&k.body, KernelBody::Gemm(g)
                if g.a.buf == b && g.b.buf != b && g.c.buf != b && rounds_a(p, g));
            match rounds {
                true => readers[b.index()].push(i),
                false => only[b.index()] = false,
            }
        }
        for b in k.writes() {
            writers[b.index()].push(i);
        }
    }
    for b in 0..readers.len() {
        if !only[b] || readers[b].is_empty() {
            continue;
        }
        let gemm = |p: &KernelProgram, i: usize| match &p.kernels[i].body {
            KernelBody::Gemm(g) => g.clone(),
            KernelBody::Loop(_) => unreachable!("only GEMMs read the temp"),
        };
        let elems = readers[b].iter().map(|&i| gemm(p, i).half_elems()).max();
        let temp = &p.buffers[b];
        let buf = BufferId(p.buffers.len() as u32);
        let copy = Buffer {
            name: format!("{}_f16", temp.name),
            dtype: DType::F16,
            elems: elems.unwrap(),
            kind: BufKind::Temp,
            init: None,
            origin: temp.origin.clone(),
        };
        p.buffers.push(copy);
        // The last GEMM that stored the copy, with what it stored.
        let mut last: Option<(usize, [usize; 6])> = None;
        for &i in &readers[b] {
            let g = gemm(p, i);
            let (rows, cols) = g.a_stored();
            let bits = |v: f32| v.to_bits() as usize;
            let key = [g.a.offset, g.a.ld, rows, cols, bits(g.alpha), bits(g.beta)];
            let kept =
                last.is_some_and(|(j, k)| k == key && !writers[b].iter().any(|&w| j < w && w < i));
            if !kept {
                last = Some((i, key));
            }
            if let KernelBody::Gemm(g) = &mut p.kernels[i].body {
                g.half = Some(Half { buf, kept });
            }
        }
    }
}
