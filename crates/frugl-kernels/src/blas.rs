//! Matrix products with the `cblas_sgemm` of a library, cut into parts
//! as in the C backend.

use crate::gemm::Product;
use frugl_ir::DType;
use std::cell::Cell;
use std::ffi::c_int;

/// `cblas_sgemm` with 32-bit integers: the order, the transposes of A and B,
/// m, n, k, alpha, A, lda, B, ldb, beta, C and ldc.
pub type Sgemm = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    f32,
    *mut f32,
    c_int,
);

/// A library's matrix product. It adds the products in its own order, so
/// the bits are not those of the interpreter.
#[derive(Copy, Clone)]
pub struct Blas {
    pub sgemm: Sgemm,
    /// Whether the library runs threads of its own. Else each thread of a
    /// step calls it.
    pub threaded: bool,
}

/// The rows of C that are worth a call of their own.
const MIN_ROWS: usize = 16;

/// A B that is not f32 is widened in blocks of this many values. A library
/// with threads of its own gets larger ones.
const FLOATS: usize = 1 << 16;
const FLOATS_THREADED: usize = 1 << 20;

/// The library reads all of A for each block. Where the rows of op(B) are as
/// long as a vocabulary, `FLOATS` hold one column. Such a product gets blocks
/// of up to this many columns in at most `COLUMNS_FLOATS` values.
const COLUMNS: usize = 64;
const COLUMNS_FLOATS: usize = 1 << 22;

/// A product of a B that is not f32 with up to this many rows of A does not
/// pay for a widened B.
pub const FEW_ROWS: usize = 8;

thread_local! {
    static WIDE: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

impl Blas {
    /// Whether the library computes `p`.
    pub fn takes(&self, p: &Product) -> bool {
        p.b.dtype == DType::F32 || p.m > FEW_ROWS
    }

    /// The columns of a block of a B that is widened.
    fn columns(&self, p: &Product) -> usize {
        let k = p.k.max(1);
        let columns = match self.threaded {
            true => FLOATS_THREADED / k,
            false if FLOATS / k < COLUMNS => (COLUMNS_FLOATS / k).min(COLUMNS),
            false => FLOATS / k,
        };
        columns.max(1)
    }

    /// The parts of `p` for `threads` threads: blocks of rows of C, or of its
    /// columns if B is widened.
    pub fn parts(&self, p: &Product, threads: usize) -> usize {
        match p.b.dtype {
            DType::F32 => (p.m / MIN_ROWS).clamp(1, threads),
            _ => p.n.div_ceil(self.columns(p)),
        }
    }

    /// Computes the parts `lo..hi` of the `parts` of `p`.
    ///
    /// # Safety
    ///
    /// As for [`Product::run`].
    pub unsafe fn run(&self, p: &Product, parts: usize, lo: usize, hi: usize) {
        // SAFETY: the ranges lie in the matrices, and `wide` has room for a
        // block of B.
        unsafe {
            if p.b.dtype == DType::F32 {
                let (first, end) = (p.m * lo / parts, p.m * hi / parts);
                let a = p.a.add(first * if p.ta { 1 } else { p.lda });
                let b = p.b.data.cast::<f32>().add(p.b_at);
                let c = p.c.add(first * p.ldc);
                self.call(p, [end - first, p.n], a, (b, p.ldb), c);
                return;
            }
            let columns = self.columns(p);
            let mut wide = WIDE.take();
            let need = columns.min(p.n) * p.k;
            if wide.len() < need {
                wide.resize(need, 0.0);
            }
            for t in lo..hi {
                let first = t * columns;
                let n = columns.min(p.n - first);
                // The rows of B as it is stored: those of the columns of
                // op(B) if it is transposed.
                let (rows, len, at) = match p.tb {
                    true => (n, p.k, first * p.ldb),
                    false => (p.k, n, first),
                };
                for r in 0..rows {
                    let to = wide[r * len..][..len].as_mut_ptr();
                    p.widen(at + r * p.ldb, len, to);
                }
                self.call(p, [p.m, n], p.a, (wide.as_ptr(), len), p.c.add(first));
            }
            WIDE.set(wide);
        }
    }

    /// Calls the library for `m` rows and `n` columns of `p`, whose first
    /// elements are at `a`, `b` and `c`.
    unsafe fn call(
        &self,
        p: &Product,
        [m, n]: [usize; 2],
        a: *const f32,
        (b, ldb): (*const f32, usize),
        c: *mut f32,
    ) {
        const ROW_MAJOR: c_int = 101;
        let turned = |t: bool| if t { 112 } else { 111 };
        let [m, n, k] = [m, n, p.k].map(|v| v as c_int);
        let [lda, ldb, ldc] = [p.lda, ldb, p.ldc].map(|v| v as c_int);
        // SAFETY: the caller gives a part of the matrices of `p`.
        unsafe {
            (self.sgemm)(
                ROW_MAJOR,
                turned(p.ta),
                turned(p.tb),
                m,
                n,
                k,
                p.alpha,
                a,
                lda,
                b,
                ldb,
                p.beta,
                c,
                ldc,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemm::alone;
    use crate::value::Mem;

    /// `cblas_sgemm` as its definition says.
    unsafe extern "C" fn plain(
        order: c_int,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    ) {
        assert_eq!(order, 101);
        let place = |turned: c_int, ld: c_int, row: c_int, col: c_int| match turned {
            111 => (row * ld + col) as usize,
            112 => (col * ld + row) as usize,
            _ => panic!("{turned} is no transpose"),
        };
        for i in 0..m {
            for j in 0..n {
                // SAFETY: the caller gives whole matrices.
                unsafe {
                    let to = c.add((i * ldc + j) as usize);
                    let mut sum = if beta == 0.0 { 0.0 } else { beta * *to };
                    for l in 0..k {
                        sum += alpha * *a.add(place(ta, lda, i, l)) * *b.add(place(tb, ldb, l, j));
                    }
                    *to = sum;
                }
            }
        }
    }

    /// The parts of a product cover it once. All values are small whole
    /// numbers, so any order of the sums gives the same bits.
    #[test]
    fn the_parts_make_up_the_product() {
        let whole = |n: usize, by: usize| (0..n).map(move |i| (i * by % 7) as f32 - 3.0);
        for case in 0..32 {
            let [ta, tb, wide, threaded, more] = [1, 2, 4, 8, 16].map(|bit| case & bit != 0);
            // The larger k leaves blocks of few columns when B is widened.
            let (m, n, k) = if more { (9, 70, 2000) } else { (50, 21, 13) };
            let (lda, ldb, ldc) = (
                if ta { m } else { k } + 3,
                if tb { k } else { n } + 2,
                n + 1,
            );
            let a: Vec<f32> = whole(lda * if ta { k } else { m }, 5).collect();
            let b: Vec<f32> = whole(4 + ldb * if tb { n } else { k }, 3).collect();
            let half: Vec<u16> = b.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let start: Vec<f32> = whole(ldc * m, 2).collect();
            let (mut want, mut got) = (start.clone(), start);
            let mut p = Product {
                ta,
                tb,
                m,
                n,
                k,
                alpha: 2.0,
                beta: 1.0,
                a: a.as_ptr(),
                lda,
                b: Mem {
                    dtype: if wide { DType::BF16 } else { DType::F32 },
                    data: match wide {
                        true => half.as_ptr().cast_mut().cast(),
                        false => b.as_ptr().cast_mut().cast(),
                    },
                    scales: std::ptr::null(),
                },
                b_at: 4,
                ldb,
                c: want.as_mut_ptr(),
                ldc,
            };
            let blas = Blas {
                sgemm: plain,
                threaded,
            };
            assert!(blas.takes(&p));
            let parts = blas.parts(&p, 4);
            assert_eq!(parts > 1, if wide { more && !threaded } else { !more });
            // SAFETY: the matrices have the sizes that `p` says.
            unsafe {
                p.run(1, &alone);
                p.c = got.as_mut_ptr();
                for part in (0..parts).rev() {
                    blas.run(&p, parts, part, part + 1);
                }
            }
            assert_eq!(got, want, "case {case}");
        }
    }

    /// The gradient of a tied head has rows as long as the vocabulary, which
    /// would leave blocks of one column.
    #[test]
    fn long_rows_get_blocks_of_64_columns() {
        let head = Product {
            ta: true,
            tb: true,
            m: 512,
            n: 576,
            k: 49152,
            alpha: 1.0,
            beta: 0.0,
            a: std::ptr::null(),
            lda: 512,
            b: Mem {
                dtype: DType::BF16,
                data: std::ptr::null_mut(),
                scales: std::ptr::null(),
            },
            b_at: 0,
            ldb: 49152,
            c: std::ptr::null_mut(),
            ldc: 576,
        };
        let blas = Blas {
            sgemm: plain,
            threaded: false,
        };
        assert_eq!(blas.parts(&head, 4), 9);
    }
}
