//! Matrix products with the `cblas_sgemm` of a library, cut into parts
//! as in the C backend.

use crate::gemm::Product;
use crate::value::{Loads, Mem, bf16, f16};
use frugl_ir::{DType, QBLOCK, fp4_code};
use std::cell::Cell;
use std::ffi::c_int;
use std::ops::Range;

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

/// A product with up to this many rows of A, such as the next token of a
/// sampler, does not pay for a B that is widened or that a library packs. If
/// the columns of op(B) lie in one piece, each element is a dot product
/// instead.
pub const FEW_ROWS: usize = 8;
/// The numbers of a B in f32 that is too large for a library to pack for one
/// row of A.
const FAR: usize = 1 << 18;

/// How many bytes ahead of its use a row of B is asked for. A dot product
/// reads it once and the CPU does not see that far ahead by itself.
const AHEAD: usize = 1024;

/// Asks for the cache lines of `bytes` bytes from `p` on, which may lie past
/// the weights.
fn prefetch(p: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    for at in (0..bytes).step_by(64) {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: a prefetch reads no value and no address makes it fault.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(at).cast()) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, bytes);
}

/// The partial sums of a dot product.
const LANES: usize = 16;

/// The columns `cols` of the rows of C as dot products, where op(A) starts at
/// `a` with rows of `lda` values.
struct Dots<'a> {
    p: &'a Product,
    a: *const f32,
    lda: usize,
    cols: Range<usize>,
}

impl Loads for Dots<'_> {
    #[inline(always)]
    unsafe fn run(self, at: impl Fn(isize) -> u32) {
        let p = self.p;
        let bytes = |values: usize| match p.b.dtype.is_quantized() {
            true => p.b.dtype.code_bytes(values) as usize,
            false => values * p.b.dtype.size(),
        };
        let ahead = AHEAD.div_ceil(bytes(p.ldb).max(1));
        for j in self.cols {
            let next = p.b.data.wrapping_add(bytes(p.b_at + (j + ahead) * p.ldb));
            prefetch(next, bytes(p.k));
            let first = p.b_at + j * p.ldb;
            for i in 0..p.m {
                // SAFETY: the rows and columns lie in the matrices.
                unsafe {
                    let a = self.a.add(i * self.lda);
                    let sum =
                        match p.b.dtype.is_quantized() && first.is_multiple_of(p.b.dtype.block()) {
                            true => dot_of_blocks(&at, a, &p.b, first, p.k),
                            false => dot(&at, a, first, p.k),
                        };
                    let c = p.c.add(i * p.ldc + j);
                    let old = if p.beta == 0.0 { 0.0 } else { p.beta * *c };
                    *c = p.alpha * sum + old;
                }
            }
        }
    }
}

/// The dot product of the `k` values at `a` with those of B from `first` on.
///
/// # Safety
///
/// Both have `k` values.
#[inline(always)]
unsafe fn dot(at: &impl Fn(isize) -> u32, a: *const f32, first: usize, k: usize) -> f32 {
    let mut sums = [0f32; LANES];
    // SAFETY: as the caller says.
    unsafe {
        let b = |l: usize| f32::from_bits(at((first + l) as isize));
        let whole = k / LANES * LANES;
        for l in (0..whole).step_by(LANES) {
            let x = *a.add(l).cast::<[f32; LANES]>();
            let mut y = [0f32; LANES];
            for (r, y) in y.iter_mut().enumerate() {
                *y = b(l + r);
            }
            for r in 0..LANES {
                sums[r] += x[r] * y[r];
            }
        }
        for l in whole..k {
            sums[l - whole] += *a.add(l) * b(l);
        }
    }
    sums.iter().sum()
}

/// The dot product of the values at `a` with the `k` quantized ones of B from
/// `first` on, the start of a block. Each block multiplies its partial sums
/// by its scale once.
///
/// # Safety
///
/// Both have `k` values.
#[inline(always)]
unsafe fn dot_of_blocks(
    value: &impl Fn(isize) -> u32,
    a: *const f32,
    b: &Mem,
    first: usize,
    k: usize,
) -> f32 {
    const { assert!(QBLOCK == 2 * LANES) };
    let mut sums = [0f32; LANES];
    let blocks = k / QBLOCK;
    // SAFETY: the blocks lie in B, and `a` has as many values.
    unsafe {
        for t in 0..blocks {
            let at = first / QBLOCK + t;
            let scale = match b.dtype {
                DType::Ternary => f16(*b.scales.add(at * QBLOCK / b.dtype.block())),
                _ => bf16(*b.scales.add(at)),
            };
            let [low, high] = *a.add(t * QBLOCK).cast::<[[f32; LANES]; 2]>();
            let mut part = [0f32; LANES];
            if b.dtype == DType::Ternary {
                let codes = b.data.add(at * QBLOCK / 4);
                for r in 0..LANES {
                    let [x, y] = [r, r + LANES]
                        .map(|r| ((*codes.add(r / 4) >> (r % 4 * 2) & 3) as i32 - 1) as f32);
                    part[r] = low[r] * x + high[r] * y;
                }
            } else if b.dtype == DType::Q4 {
                let codes = *b.data.add(at * LANES).cast::<[u8; LANES]>();
                for r in 0..LANES {
                    let [x, y] = [codes[r] & 15, codes[r] >> 4].map(|q| (q as i32 - 8) as f32);
                    part[r] = low[r] * x + high[r] * y;
                }
            } else if b.dtype == DType::Fp4 {
                let codes = *b.data.add(at * LANES).cast::<[u8; LANES]>();
                for r in 0..LANES {
                    let [x, y] = [codes[r] & 15, codes[r] >> 4].map(|q| fp4_code(q) as f32);
                    part[r] = low[r] * x + high[r] * y;
                }
            } else {
                let [x, y] = *b.data.add(at * QBLOCK).cast::<[[i8; LANES]; 2]>();
                for r in 0..LANES {
                    part[r] = low[r] * x[r] as f32 + high[r] * y[r] as f32;
                }
            }
            for (sum, part) in sums.iter_mut().zip(part) {
                *sum += part * scale;
            }
        }
        let done = blocks * QBLOCK;
        let rest = dot(value, a.add(done), first + done, k - done);
        sums.iter().sum::<f32>() + rest
    }
}

/// Computes the columns `cols` of the rows of C as dot products.
///
/// # Safety
///
/// As for [`Product::run`].
#[inline(always)]
unsafe fn dots(p: &Product, cols: Range<usize>) {
    // SAFETY: the rows and columns lie in the matrices.
    unsafe {
        let mut turned = Vec::new();
        let (mut a, mut lda) = (p.a, p.lda);
        if p.ta {
            turned.extend((0..p.m * p.k).map(|i| *a.add(i % p.k * lda + i / p.k)));
            (a, lda) = (turned.as_ptr(), p.k);
        }
        p.b.loads(Dots { p, a, lda, cols });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dots_avx2(p: &Product, cols: Range<usize>) {
    // SAFETY: as the caller says.
    unsafe { dots(p, cols) }
}

thread_local! {
    static WIDE: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

impl Blas {
    /// Whether `p` is computed here, by the library or as dot products.
    pub fn takes(&self, p: &Product) -> bool {
        p.b.dtype == DType::F32 || p.m > FEW_ROWS || self.dots(p)
    }

    /// Whether dot products are the fastest way to compute `p`. The more it
    /// takes to widen B, the more rows they pay for.
    fn dots(&self, p: &Product) -> bool {
        let most = match p.b.dtype {
            DType::F32 => (!self.threaded && p.n * p.k >= FAR) as usize,
            dtype if dtype.is_quantized() => FEW_ROWS,
            _ => FEW_ROWS / 2,
        };
        p.tb && p.m <= most
    }

    /// Whether the library runs threads of its own for `p`, so that its
    /// parts run one by one.
    pub fn alone(&self, p: &Product) -> bool {
        self.threaded && self.takes(p) && !self.dots(p)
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
            _ if self.dots(p) => threads.min(p.n).max(1),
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
            if self.dots(p) {
                let cols = p.n * lo / parts..p.n * hi / parts;
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    return dots_avx2(p, cols);
                }
                return dots(p, cols);
            }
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

    /// Few rows of A times weights that are not f32, with whole numbers, for
    /// weights that start at a block of a quantized B and within one.
    #[test]
    fn few_rows_are_dot_products() {
        let (m, n, k, lda, ldb, ldc) = (3, 21, 77, 80, 96, 22);
        let types = [
            DType::BF16,
            DType::F16,
            DType::Q8,
            DType::Q4,
            DType::Ternary,
            DType::Fp4,
        ];
        for (dtype, b_at, ta) in types
            .iter()
            .flat_map(|t| [(t, 0, false), (t, 32, true), (t, 5, false)])
        {
            let a: Vec<f32> = (0..lda * k).map(|i| (i * 5 % 7) as f32 - 3.0).collect();
            // For fp4 a number is a code of 4 bits, which picks its value.
            let codes: Vec<i32> = (0..b_at + ldb * n)
                .map(|i| match dtype {
                    DType::Fp4 => (i * 3 % 16) as i32,
                    _ => (i * 3 % 13) as i32 - 7,
                })
                .collect();
            let zero = if *dtype == DType::Fp4 { 0 } else { 8 };
            let half = |v: i32| frugl_interp::to_bf16(v as f32);
            let mut data: Vec<u8> = match dtype {
                DType::BF16 => codes.iter().flat_map(|&v| half(v).to_ne_bytes()).collect(),
                DType::F16 => (codes.iter())
                    .flat_map(|&v| frugl_interp::to_f16(v as f32).to_ne_bytes())
                    .collect(),
                DType::Q8 => codes.iter().map(|&v| v as i8 as u8).collect(),
                DType::Ternary => (codes.chunks(4))
                    .map(|c| {
                        (0..)
                            .zip(c)
                            .fold(0, |b, (j, &v)| b | (v.rem_euclid(3) as u8) << (2 * j))
                    })
                    .collect(),
                _ => {
                    let mut b = vec![0; codes.len().next_multiple_of(QBLOCK) / 2];
                    for (i, v) in codes.iter().enumerate() {
                        let shift = if i % QBLOCK < LANES { 0 } else { 4 };
                        b[i / QBLOCK * LANES + i % LANES] |= ((v + zero) as u8) << shift;
                    }
                    b
                }
            };
            let scale = |v: i32| match dtype {
                DType::Ternary => frugl_interp::to_f16(v as f32),
                _ => half(v),
            };
            let scales: Vec<u16> = (0..=codes.len() / QBLOCK)
                .map(|i| scale(1 + i as i32 % 3))
                .collect();
            let start: Vec<f32> = (0..ldc * m).map(|i| (i % 5) as f32).collect();
            let mut want = start.clone();
            let mut p = Product {
                ta,
                tb: true,
                m,
                n,
                k,
                alpha: 2.0,
                beta: 1.0,
                a: a.as_ptr(),
                lda,
                b: Mem {
                    dtype: *dtype,
                    data: data.as_mut_ptr(),
                    scales: scales.as_ptr(),
                },
                b_at,
                ldb,
                c: want.as_mut_ptr(),
                ldc,
            };
            let blas = Blas {
                sgemm: plain,
                threaded: true,
            };
            assert!(blas.takes(&p) && !blas.alone(&p));
            let parts = blas.parts(&p, 4);
            assert_eq!(parts, 4);
            let (mut got, mut slow) = (start.clone(), start);
            // SAFETY: the matrices have the sizes that `p` says.
            unsafe {
                p.run(1, &alone);
                p.c = got.as_mut_ptr();
                for part in (0..parts).rev() {
                    blas.run(&p, parts, part, part + 1);
                }
                p.c = slow.as_mut_ptr();
                dots(&p, 0..n);
            }
            assert!(got == want && slow == want, "{dtype} from {b_at}");

            // Beta 0 does not read C, and a limit can leave no columns.
            (p.beta, p.c) = (0.0, want.as_mut_ptr());
            let mut got = vec![f32::NAN; ldc * m];
            // SAFETY: as above.
            unsafe {
                p.run(1, &alone);
                p.c = got.as_mut_ptr();
                blas.run(&p, 1, 0, 1);
                let first = |v: &[f32]| v[..n].to_vec();
                assert_eq!(first(&got), first(&want), "{dtype} from {b_at}");
                p.n = 0;
                let parts = blas.parts(&p, 4);
                got.fill(f32::NAN);
                p.c = got.as_mut_ptr();
                blas.run(&p, parts, 0, parts);
                assert!(got.iter().all(|x| x.is_nan()), "{dtype} from {b_at}");
            }

            // Only a B that is slow to widen pays for more rows.
            p.m = FEW_ROWS;
            assert_eq!(blas.takes(&p), dtype.is_quantized());
            // Columns that do not lie in one piece are no dot products, and
            // the library does not get them either.
            p.tb = false;
            assert!(!blas.takes(&p));
        }
    }

    /// One row times a large B in f32, which a library would pack first.
    #[test]
    fn a_row_times_a_large_b_is_dot_products() {
        let (n, k) = (521, 520);
        let a: Vec<f32> = (0..2 * k).map(|i| (i * 5 % 7) as f32 - 3.0).collect();
        let mut b: Vec<f32> = (0..n * k).map(|i| (i * 3 % 13) as f32 - 7.0).collect();
        let (mut want, mut got) = (vec![0f32; n], vec![0f32; n]);
        let mut p = Product {
            ta: false,
            tb: true,
            m: 1,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
            a: a.as_ptr(),
            lda: k,
            b: Mem {
                dtype: DType::F32,
                data: b.as_mut_ptr().cast(),
                scales: std::ptr::null(),
            },
            b_at: 0,
            ldb: k,
            c: want.as_mut_ptr(),
            ldc: n,
        };
        let mut blas = Blas {
            sgemm: plain,
            threaded: false,
        };
        let parts = blas.parts(&p, 4);
        assert_eq!(parts, 4);
        // SAFETY: the matrices have the sizes that `p` says.
        unsafe {
            p.run(1, &alone);
            p.c = got.as_mut_ptr();
            blas.run(&p, parts, 0, parts);
        }
        assert!(got == want);

        // Two rows and a library with threads of its own go to the library.
        p.m = 2;
        assert!(!blas.dots(&p));
        (p.m, blas.threaded) = (1, true);
        assert!(!blas.dots(&p));
    }
}
