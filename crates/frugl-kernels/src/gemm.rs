//! Matrix products. An element of the result adds its products in the order
//! of `k`, each with one multiply and one add, as the portable GEMM of the
//! C backend does. So its bits do not depend on the size of the blocks, on
//! the CPU or on the threads.

use crate::value::{Loads, Mem};
use frugl_ir::DType;
use std::cell::Cell;
use std::ops::Range;

/// The rows and columns of the block that a kernel keeps in registers.
pub const MR: usize = 6;
pub const NR: usize = 16;

/// The products of each element that one pass adds, and the rows and
/// columns of a tile. A packed block of A fits in the second cache and a
/// panel of B in the first one.
const KC: usize = 256;
const MC: usize = 96;
const NC: usize = 256;

/// `C = alpha * op(A) * op(B) + beta * C`, where element 0 of each matrix is
/// at its pointer.
#[derive(Clone)]
pub struct Product {
    pub ta: bool,
    pub tb: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub alpha: f32,
    pub beta: f32,
    pub a: *const f32,
    pub lda: usize,
    pub b: Mem,
    /// Element 0 of B in the buffer.
    pub b_at: usize,
    pub ldb: usize,
    pub c: *mut f32,
    pub ldc: usize,
}

// SAFETY: threads that share a product write different tiles of C.
unsafe impl Sync for Product {}

/// Loads `n` elements from `first` on to `to`.
struct Widen {
    first: usize,
    to: *mut f32,
    n: usize,
}

impl Loads for Widen {
    #[inline(always)]
    unsafe fn run(self, at: impl Fn(isize) -> u32) {
        for i in 0..self.n {
            // SAFETY: the caller has room for `n` values at `to`.
            unsafe { *self.to.add(i) = f32::from_bits(at((self.first + i) as isize)) };
        }
    }
}

/// Six rows of A: the element of row `r` for product `l` is at
/// `r * down + l * right`.
#[derive(Copy, Clone)]
struct Rows {
    at: *const f32,
    down: usize,
    right: usize,
}

type Kernel = unsafe fn(usize, Rows, *const f32, *mut f32, usize, bool);

thread_local! {
    static ROOM: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// The kernel for this CPU: adds `kc` products to each element of a block of
/// C, which starts from 0 if the last argument is true.
fn kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return kernel_avx2;
    }
    kernel_any
}

unsafe fn kernel_any(kc: usize, a: Rows, b: *const f32, c: *mut f32, ldc: usize, zero: bool) {
    let mut v = [[0f32; NR]; MR];
    // SAFETY: the caller gives panels of `kc` columns and a whole block of C.
    unsafe {
        if !zero {
            for (r, v) in v.iter_mut().enumerate() {
                *v = *c.add(r * ldc).cast();
            }
        }
        for l in 0..kc {
            let y = &*b.add(l * NR).cast::<[f32; NR]>();
            for (r, v) in v.iter_mut().enumerate() {
                let x = *a.at.add(r * a.down + l * a.right);
                for (v, y) in v.iter_mut().zip(y) {
                    *v += x * y;
                }
            }
        }
        for (r, v) in v.iter().enumerate() {
            *c.add(r * ldc).cast() = *v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_avx2(kc: usize, a: Rows, b: *const f32, c: *mut f32, ldc: usize, zero: bool) {
    use std::arch::x86_64::*;
    // SAFETY: the caller gives panels of `kc` columns and a whole block of C.
    unsafe {
        let mut v = [[_mm256_setzero_ps(); 2]; MR];
        if !zero {
            for (r, v) in v.iter_mut().enumerate() {
                let c = c.add(r * ldc);
                *v = [_mm256_loadu_ps(c), _mm256_loadu_ps(c.add(8))];
            }
        }
        for l in 0..kc {
            let (x, b) = (a.at.add(l * a.right), b.add(l * NR));
            let b = [_mm256_loadu_ps(b), _mm256_loadu_ps(b.add(8))];
            for (r, v) in v.iter_mut().enumerate() {
                let x = _mm256_broadcast_ss(&*x.add(r * a.down));
                for (v, b) in v.iter_mut().zip(b) {
                    *v = _mm256_add_ps(*v, _mm256_mul_ps(x, b));
                }
            }
        }
        for (r, v) in v.iter().enumerate() {
            let c = c.add(r * ldc);
            _mm256_storeu_ps(c, v[0]);
            _mm256_storeu_ps(c.add(8), v[1]);
        }
    }
}

/// Writes element `(r, c)` of a matrix to `(c, r)` of another one. The rows
/// of one are `lf` apart and those of the other `lt`.
///
/// # Safety
///
/// Both matrices lie in their buffers.
pub unsafe fn turn(from: *const f32, lf: usize, [rows, cols]: [usize; 2], to: *mut f32, lt: usize) {
    for c in 0..cols {
        for r in 0..rows {
            // SAFETY: as the caller says.
            unsafe { *to.add(c * lt + r) = *from.add(r * lf + c) };
        }
    }
}

impl Product {
    /// Loads `n` elements of B as f32 to `to`, from element `at` after
    /// [`Product::b_at`] on.
    ///
    /// # Safety
    ///
    /// The elements lie in B, and `to` has room for them.
    pub unsafe fn widen(&self, at: usize, n: usize, to: *mut f32) {
        let first = self.b_at + at;
        // SAFETY: as the caller says.
        unsafe { self.b.loads(Widen { first, to, n }) }
    }

    /// The tiles of C, numbered down each column of tiles.
    pub fn tiles(&self) -> usize {
        self.m.div_ceil(MC) * self.n.div_ceil(NC)
    }

    /// The first of `rows` that a kernel cannot read in A itself. It can read
    /// whole blocks whose rows lie in one piece each.
    fn packed(&self, rows: &Range<usize>) -> usize {
        match !self.ta && self.alpha == 1.0 {
            true => rows.end - rows.len() % MR,
            false => rows.start,
        }
    }

    /// Computes the tiles `lo..hi`. Those of a column share the packed B.
    ///
    /// # Safety
    ///
    /// The matrices lie in memory that no other thread writes, and C in
    /// memory of which no other thread uses these tiles.
    pub unsafe fn run(&self, lo: usize, hi: usize) {
        let kernel = kernel();
        let down = self.m.div_ceil(MC);
        let kp = self.k.min(KC);
        let a_len = self.m.min(MC).next_multiple_of(MR) * kp;
        let b_len = self.n.min(NC).next_multiple_of(NR) * kp;
        let mut room = ROOM.take();
        let need = a_len + b_len + self.n.min(NC).max(kp);
        if room.len() < need {
            room.resize(need, 0.0);
        }
        let (ap, rest) = room.split_at_mut(a_len);
        let (bp, line) = rest.split_at_mut(b_len);
        let mut t = lo;
        while t < hi {
            let (col, first) = (t / down, t % down);
            let end = down.min(first + hi - t);
            let cols = col * NC..self.n.min((col + 1) * NC);
            let mut k0 = 0;
            loop {
                let ks = k0..self.k.min(k0 + KC);
                // SAFETY: the ranges lie in the matrices.
                unsafe {
                    self.pack_b(cols.clone(), ks.clone(), bp, line);
                    for i in first..end {
                        let rows = i * MC..self.m.min((i + 1) * MC);
                        self.pack_a(self.packed(&rows)..rows.end, ks.clone(), ap);
                        self.tile(kernel, rows, cols.clone(), ks.clone(), ap, bp);
                    }
                }
                k0 += KC;
                if k0 >= self.k {
                    break;
                }
            }
            t += end - first;
        }
        ROOM.set(room);
    }

    /// Adds the products of blocks to a tile of C.
    unsafe fn tile(
        &self,
        kernel: Kernel,
        rows: Range<usize>,
        cols: Range<usize>,
        ks: Range<usize>,
        ap: &[f32],
        bp: &[f32],
    ) {
        let (kc, zero) = (ks.len(), ks.start == 0 && self.beta == 0.0);
        let scale = if ks.start == 0 { self.beta } else { 1.0 };
        let packed = self.packed(&rows);
        for j in cols.clone().step_by(NR) {
            let nr = NR.min(cols.end - j);
            let b = bp[(j - cols.start) * kc..].as_ptr();
            for i in rows.clone().step_by(MR) {
                let mr = MR.min(rows.end - i);
                let a = if i >= packed {
                    Rows {
                        at: ap[(i - packed) * kc..].as_ptr(),
                        down: 1,
                        right: MR,
                    }
                } else {
                    Rows {
                        at: self.a.wrapping_add(i * self.lda + ks.start),
                        down: self.lda,
                        right: 1,
                    }
                };
                // SAFETY: the element lies in C, and the block too if it is
                // whole. The panels have `kc` columns.
                unsafe {
                    let c = self.c.add(i * self.ldc + j);
                    if mr == MR && nr == NR && (zero || scale == 1.0) {
                        kernel(kc, a, b, c, self.ldc, zero);
                        continue;
                    }
                    let mut part = [0f32; MR * NR];
                    for r in 0..if zero { 0 } else { mr } {
                        for q in 0..nr {
                            part[r * NR + q] = scale * *c.add(r * self.ldc + q);
                        }
                    }
                    kernel(kc, a, b, part.as_mut_ptr(), NR, zero);
                    for r in 0..mr {
                        for q in 0..nr {
                            *c.add(r * self.ldc + q) = part[r * NR + q];
                        }
                    }
                }
            }
        }
    }

    /// Packs alpha * op(A) in panels of `MR` rows, filled up with zeros.
    unsafe fn pack_a(&self, rows: Range<usize>, ks: Range<usize>, to: &mut [f32]) {
        let kc = ks.len();
        for (i, p) in (rows.clone().step_by(MR)).zip(to.chunks_mut((MR * kc).max(1))) {
            let w = MR.min(rows.end - i);
            if w < MR {
                p.fill(0.0);
            }
            // SAFETY: the caller gives ranges in A.
            unsafe {
                if self.ta {
                    for (l, p) in ks.clone().zip(p.as_chunks_mut::<MR>().0) {
                        let a = std::slice::from_raw_parts(self.a.add(l * self.lda + i), w);
                        for (p, &a) in p.iter_mut().zip(a) {
                            *p = self.alpha * a;
                        }
                    }
                } else {
                    for r in 0..w {
                        let a = self.a.add((i + r) * self.lda + ks.start);
                        let a = std::slice::from_raw_parts(a, kc);
                        for (p, &a) in p.as_chunks_mut::<MR>().0.iter_mut().zip(a) {
                            p[r] = self.alpha * a;
                        }
                    }
                }
            }
        }
    }

    /// Packs op(B) in panels of `NR` columns, filled up with zeros. `line`
    /// has room for a row of a B that is not f32.
    unsafe fn pack_b(
        &self,
        cols: Range<usize>,
        ks: Range<usize>,
        to: &mut [f32],
        line: &mut [f32],
    ) {
        let (kc, nc) = (ks.len(), cols.len());
        let to = &mut to[..nc.next_multiple_of(NR) * kc];
        if nc % NR != 0 {
            to[nc / NR * NR * kc..].fill(0.0);
        }
        let mut row = |r: usize, at: usize, n: usize| -> *const f32 {
            let first = self.b_at + r * self.ldb + at;
            // SAFETY: the caller gives ranges in B, and `line` has room for
            // the longer one.
            unsafe {
                if self.b.dtype == DType::F32 {
                    return self.b.data.cast::<f32>().add(first).cast_const();
                }
                let to = line[..n].as_mut_ptr();
                self.b.loads(Widen { first, to, n });
                to
            }
        };
        // SAFETY: `row` gives as many values as it is asked for.
        unsafe {
            if self.tb {
                for j in 0..nc {
                    let b = std::slice::from_raw_parts(row(cols.start + j, ks.start, kc), kc);
                    let p = &mut to[j / NR * NR * kc..][..NR * kc];
                    for (p, &b) in p.as_chunks_mut::<NR>().0.iter_mut().zip(b) {
                        p[j % NR] = b;
                    }
                }
            } else {
                for l in 0..kc {
                    let b = std::slice::from_raw_parts(row(ks.start + l, cols.start, nc), nc);
                    for (j, b) in b.chunks(NR).enumerate() {
                        to[(j * kc + l) * NR..][..b.len()].copy_from_slice(b);
                    }
                }
            }
        }
    }
}
