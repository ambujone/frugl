//! Matrix products. An element of the result adds its products in the order
//! of `k`, each with one multiply and one add, as the portable GEMM of the
//! C backend does. So its bits do not depend on the size of the blocks, on
//! the CPU or on the threads.

use crate::value::{Loads, Mem};
use frugl_ir::DType;
use std::cell::Cell;
use std::ops::Range;

/// The rows and columns of the block that a kernel keeps in registers. With
/// AVX-512 it has 12 rows and 32 columns instead.
pub const MR: usize = 6;
pub const NR: usize = 16;

/// The products of each element that one pass adds, and the rows and
/// columns of a tile. A panel of B fits in the first cache.
const KC: usize = 256;
const MC: usize = 36;
const NC: usize = 256;
/// The columns of B that are packed at once, which all threads read.
const COLS: usize = 1024;

/// Runs a function on ranges that make up `0..count`, such as on threads.
pub type Each<'a> = &'a dyn Fn(usize, &(dyn Fn(usize, usize) + Sync));

/// An [`Each`] that stays on this thread.
pub fn alone(count: usize, run: &(dyn Fn(usize, usize) + Sync)) {
    run(0, count)
}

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

/// Rows of A: the element of row `r` for product `l` is at
/// `r * down + l * right`.
#[derive(Copy, Clone)]
struct Rows {
    at: *const f32,
    down: usize,
    right: usize,
}

type Kernel = unsafe fn(usize, Rows, *const f32, *mut f32, usize, bool);

thread_local! {
    /// Room for a part of B and for a part of A.
    static ROOM: [Cell<Vec<f32>>; 2] = const { [Cell::new(Vec::new()), Cell::new(Vec::new())] };
}

fn avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The kernel for blocks of `cols` columns on this CPU: adds `kc` products to
/// each element of a block of C, which starts from 0 if the last argument is
/// true.
fn kernel(cols: usize) -> Kernel {
    #[cfg(target_arch = "x86_64")]
    if cols > NR {
        return kernel_avx512;
    }
    debug_assert_eq!(cols, NR);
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

/// The kernel of 12 rows and 32 columns, for rows of A that are packed. Row
/// `$r` of the block has the registers `$x` and `$y`. The intrinsics of
/// AVX-512 need a newer Rust than frugl does.
#[cfg(target_arch = "x86_64")]
unsafe fn kernel_avx512(kc: usize, a: Rows, b: *const f32, c: *mut f32, ldc: usize, zero: bool) {
    macro_rules! block {
        ($($r:tt $x:tt $y:tt)*) => {
            std::arch::asm!(
                $(
                    concat!("vpxord ", $x, ", ", $x, ", ", $x),
                    concat!("vpxord ", $y, ", ", $y, ", ", $y),
                )*
                "test {zero}, {zero}",
                "jne 3f",
                "mov {at}, {c}",
                $(
                    concat!("vmovups ", $x, ", [{at}]"),
                    concat!("vmovups ", $y, ", [{at} + 64]"),
                    "add {at}, {ldc}",
                )*
                "3:",
                "test {kc}, {kc}",
                "je 4f",
                "2:",
                "vmovups zmm24, [{b}]",
                "vmovups zmm25, [{b} + 64]",
                $(
                    concat!("vbroadcastss zmm26, [{a} + 4 * ", $r, "]"),
                    "vmulps zmm27, zmm24, zmm26",
                    "vmulps zmm28, zmm25, zmm26",
                    concat!("vaddps ", $x, ", ", $x, ", zmm27"),
                    concat!("vaddps ", $y, ", ", $y, ", zmm28"),
                )*
                "add {a}, 4 * 12",
                "add {b}, 128",
                "dec {kc}",
                "jne 2b",
                "4:",
                $(
                    concat!("vmovups [{c}], ", $x),
                    concat!("vmovups [{c} + 64], ", $y),
                    "add {c}, {ldc}",
                )*
                "vzeroupper",
                kc = inout(reg) kc => _,
                a = inout(reg) a.at => _,
                b = inout(reg) b => _,
                c = inout(reg) c => _,
                ldc = in(reg) 4 * ldc,
                zero = in(reg) zero as usize,
                at = out(reg) _,
                $(out($x) _, out($y) _,)*
                out("zmm24") _, out("zmm25") _, out("zmm26") _,
                out("zmm27") _, out("zmm28") _,
                options(nostack),
            )
        };
    }
    // SAFETY: the caller gives panels of `kc` columns and a whole block of C,
    // and the CPU has AVX-512.
    unsafe {
        block! {
            0 "zmm0" "zmm1"
            1 "zmm2" "zmm3"
            2 "zmm4" "zmm5"
            3 "zmm6" "zmm7"
            4 "zmm8" "zmm9"
            5 "zmm10" "zmm11"
            6 "zmm12" "zmm13"
            7 "zmm14" "zmm15"
            8 "zmm16" "zmm17"
            9 "zmm18" "zmm19"
            10 "zmm20" "zmm21"
            11 "zmm22" "zmm23"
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

/// The memory for a part of B. Threads write different panels of it.
#[derive(Copy, Clone)]
struct Panels(*mut f32);

// SAFETY: as above.
unsafe impl Sync for Panels {}

impl Panels {
    /// The numbers from `at` on.
    fn at(&self, at: usize) -> *mut f32 {
        self.0.wrapping_add(at)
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

    /// The first of `rows` that a kernel cannot read in A itself. It can read
    /// whole blocks whose rows lie in one piece each, except those of AVX-512.
    fn packed<const M: usize>(&self, rows: &Range<usize>) -> usize {
        match !self.ta && self.alpha == 1.0 && M == MR {
            true => rows.end - rows.len() % M,
            false => rows.start,
        }
    }

    /// Computes C on `threads` threads, which `each` runs.
    ///
    /// # Safety
    ///
    /// The matrices lie in memory that nothing else writes, and C in memory
    /// that nothing else uses.
    pub unsafe fn run(&self, threads: usize, each: Each) {
        // SAFETY: as the caller says.
        unsafe {
            match avx512() && self.m > MR {
                true => self.blocks::<12, 32>(threads, each),
                false => self.blocks::<MR, NR>(threads, each),
            }
        }
    }

    /// [`Product::run`] with kernels for `M` rows and `N` columns.
    unsafe fn blocks<const M: usize, const N: usize>(&self, threads: usize, each: Each) {
        // SAFETY: the threads get different columns.
        unsafe {
            if self.m > M {
                return self.columns::<M, N>(0..self.n, threads, each);
            }
            // So few rows read each packed column once. Each thread packs its
            // own.
            each(self.n.div_ceil(NC), &|lo, hi| {
                self.columns::<M, N>(lo * NC..self.n.min(hi * NC), 1, &alone)
            });
        }
    }

    /// Computes some columns of C.
    unsafe fn columns<const M: usize, const N: usize>(
        &self,
        all: Range<usize>,
        threads: usize,
        each: Each,
    ) {
        let mut room = ROOM.with(|r| r[0].take());
        let need = all.len().min(COLS).next_multiple_of(N) * self.k.min(KC) + 16;
        if room.len() < need {
            room.resize(need, 0.0);
        }
        // Vectors of 16 numbers then lie in one cache line each.
        let b = Panels(room.as_mut_ptr());
        let b = Panels(b.at(b.0.align_offset(64).min(16)));
        let panels = self.m.div_ceil(M);
        for j0 in all.clone().step_by(COLS) {
            let cols = j0..all.end.min(j0 + COLS);
            let wide = cols.len().div_ceil(NC);
            // As much work for each thread, if there are enough rows.
            let mut high = self.m.div_ceil(MC);
            if !(high * wide).is_multiple_of(threads) {
                high = high.next_multiple_of(threads);
            }
            let high = high.min(panels);
            let mut k0 = 0;
            loop {
                let ks = k0..self.k.min(k0 + KC);
                let kc = ks.len();
                each(cols.len().div_ceil(N), &|lo, hi| {
                    let cols = cols.start + lo * N..cols.end.min(cols.start + hi * N);
                    let len = cols.len().next_multiple_of(N) * kc;
                    // SAFETY: the room has these panels and no other thread
                    // writes them.
                    unsafe {
                        let to = std::slice::from_raw_parts_mut(b.at(lo * N * kc), len);
                        self.pack_b::<N>(cols, ks.clone(), to);
                    }
                });
                // The tiles are numbered along each row of tiles, which reads
                // the same rows of A.
                each(high * wide, &|lo, hi| {
                    let mut ap = ROOM.with(|r| r[1].take());
                    let mut t = lo;
                    while t < hi {
                        let (row, first) = (t / wide, t % wide);
                        let end = wide.min(first + hi - t);
                        let row_at = |row: usize| self.m.min(panels * row / high * M);
                        let rows = row_at(row)..row_at(row + 1);
                        let cols = cols.start + first * NC..cols.end.min(cols.start + end * NC);
                        // SAFETY: the ranges lie in the matrices, all panels
                        // of B are packed, and no other thread has this tile.
                        unsafe {
                            self.pack_a::<M>(
                                self.packed::<M>(&rows)..rows.end,
                                ks.clone(),
                                &mut ap,
                            );
                            self.tile::<M, N>(rows, cols, ks.clone(), &ap, b.at(first * NC * kc));
                        }
                        t += end - first;
                    }
                    ROOM.with(|r| r[1].set(ap));
                });
                k0 += KC;
                if k0 >= self.k {
                    break;
                }
            }
        }
        ROOM.with(|r| r[0].set(room));
    }

    /// Adds the products of blocks to a tile of C. `ap` and `bp` have the
    /// packed parts of A and B.
    unsafe fn tile<const M: usize, const N: usize>(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
        ks: Range<usize>,
        ap: &[f32],
        bp: *const f32,
    ) {
        let (kc, zero) = (ks.len(), ks.start == 0 && self.beta == 0.0);
        let scale = if ks.start == 0 { self.beta } else { 1.0 };
        let packed = self.packed::<M>(&rows);
        let kernel = kernel(N);
        for j in cols.clone().step_by(N) {
            let nr = N.min(cols.end - j);
            let b = bp.wrapping_add((j - cols.start) * kc);
            for i in rows.clone().step_by(M) {
                let mr = M.min(rows.end - i);
                let a = if i >= packed {
                    Rows {
                        at: ap[(i - packed) * kc..].as_ptr(),
                        down: 1,
                        right: M,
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
                    if mr == M && nr == N && (zero || scale == 1.0) {
                        kernel(kc, a, b, c, self.ldc, zero);
                        continue;
                    }
                    let mut part = [[0f32; N]; M];
                    let rows = part.iter_mut().take(mr).enumerate();
                    for (r, part) in rows.take(if zero { 0 } else { mr }) {
                        for (q, part) in part[..nr].iter_mut().enumerate() {
                            *part = scale * *c.add(r * self.ldc + q);
                        }
                    }
                    kernel(kc, a, b, part.as_mut_ptr().cast(), N, zero);
                    for (r, part) in part.iter().take(mr).enumerate() {
                        for (q, part) in part[..nr].iter().enumerate() {
                            *c.add(r * self.ldc + q) = *part;
                        }
                    }
                }
            }
        }
    }

    /// Packs alpha * op(A) in panels of `M` rows, filled up with zeros.
    unsafe fn pack_a<const M: usize>(
        &self,
        rows: Range<usize>,
        ks: Range<usize>,
        to: &mut Vec<f32>,
    ) {
        let kc = ks.len();
        let need = rows.len().next_multiple_of(M) * kc;
        if to.len() < need {
            to.resize(need, 0.0);
        }
        for (i, p) in (rows.clone().step_by(M)).zip(to.chunks_mut((M * kc).max(1))) {
            let w = M.min(rows.end - i);
            if w < M {
                p.fill(0.0);
            }
            // SAFETY: the caller gives ranges in A.
            unsafe {
                if self.ta {
                    for (l, p) in ks.clone().zip(p.as_chunks_mut::<M>().0) {
                        let a = std::slice::from_raw_parts(self.a.add(l * self.lda + i), w);
                        p[..w].copy_from_slice(a);
                    }
                } else {
                    let a = self.a.add(i * self.lda + ks.start);
                    turn(a, self.lda, [w, kc], p.as_mut_ptr(), M);
                }
            }
            if self.alpha != 1.0 {
                p.iter_mut().for_each(|p| *p *= self.alpha);
            }
        }
    }

    /// Packs op(B) in panels of `N` columns, filled up with zeros.
    unsafe fn pack_b<const N: usize>(&self, cols: Range<usize>, ks: Range<usize>, to: &mut [f32]) {
        /// The products of a B that is not f32 which are read at once.
        const STEP: usize = 64;
        let kc = ks.len();
        for (p, j) in (to.chunks_mut((N * kc).max(1))).zip(cols.clone().step_by(N)) {
            let w = N.min(cols.end - j);
            if w < N {
                p.fill(0.0);
            }
            // SAFETY: the caller gives ranges in B, and the panel has room for
            // `kc` rows of `N` numbers.
            unsafe {
                let to = p.as_mut_ptr();
                let f32s = self.b.dtype == DType::F32;
                let b = self.b.data.cast::<f32>().wrapping_add(self.b_at);
                match (self.tb, f32s) {
                    (true, true) => {
                        let b = b.add(j * self.ldb + ks.start);
                        turn(b, self.ldb, [w, kc], to, N);
                    }
                    (true, false) => {
                        let mut line = [[0f32; STEP]; N];
                        for l in (0..kc).step_by(STEP) {
                            let n = STEP.min(kc - l);
                            for (r, line) in line.iter_mut().take(w).enumerate() {
                                let at = (j + r) * self.ldb + ks.start + l;
                                self.widen(at, n, line.as_mut_ptr());
                            }
                            turn(line.as_ptr().cast(), STEP, [w, n], to.add(l * N), N);
                        }
                    }
                    (false, true) => {
                        for l in 0..kc {
                            let b = b.add((ks.start + l) * self.ldb + j);
                            match w == N {
                                // A length that is known needs no call.
                                true => *to.add(l * N).cast::<[f32; N]>() = *b.cast(),
                                false => std::ptr::copy_nonoverlapping(b, to.add(l * N), w),
                            }
                        }
                    }
                    (false, false) => {
                        for l in 0..kc {
                            self.widen((ks.start + l) * self.ldb + j, w, to.add(l * N));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs three parts at once, the last one here. They also start in the
    /// middle of a row of tiles.
    fn threads(count: usize, run: &(dyn Fn(usize, usize) + Sync)) {
        let (a, b) = (count / 6, count * 5 / 9);
        std::thread::scope(|s| {
            s.spawn(|| run(b, count));
            s.spawn(|| run(a, b));
            run(0, a);
        });
    }

    #[test]
    fn a_product_has_the_bits_of_the_plain_loop() {
        let number = |k: usize| (k * 7919 % 1009) as f32 / 300.0 - 1.7;
        let sizes = (0..=26).map(|m| (m, 37 - m, 5 + m));
        let large = [
            (40, 65, 257),
            (3, 300, 2),
            (75, 1100, 3),
            (75, 600, 300),
            (4, 5, 0),
        ];
        for (m, n, k) in sizes.chain(large) {
            for (i, (ta, tb)) in [(false, false), (true, false), (false, true), (true, true)]
                .into_iter()
                .enumerate()
            {
                let (alpha, beta) = [(1.0, 0.0), (0.3, 1.0), (1.0, 0.7)][(m + i) % 3];
                // Each matrix has one more column than it needs.
                let lda = if ta { m } else { k } + 1;
                let ldb = if tb { k } else { n } + 1;
                let ldc = n + 1;
                let a: Vec<f32> = (0..lda * m.max(k)).map(number).collect();
                let b: Vec<f32> = (0..ldb * n.max(k)).map(|i| number(i + 77)).collect();
                // Beta 0 does not read C.
                let first = |i| if beta == 0.0 { f32::NAN } else { number(i + 5) };
                let start: Vec<f32> = (0..ldc * m).map(first).collect();
                let mut want = start.clone();
                for (r, row) in want.chunks_exact_mut(ldc).enumerate() {
                    for (c, v) in row[..n].iter_mut().enumerate() {
                        let mut sum = if beta == 0.0 { 0.0 } else { beta * *v };
                        for l in 0..k {
                            let a = a[if ta { l * lda + r } else { r * lda + l }];
                            sum += alpha * a * b[if tb { c * ldb + l } else { l * ldb + c }];
                        }
                        *v = sum;
                    }
                }
                for shape in 0..if avx512() { 4 } else { 2 } {
                    let mut got = start.clone();
                    let p = Product {
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha,
                        beta,
                        a: a.as_ptr(),
                        lda,
                        b: Mem {
                            dtype: DType::F32,
                            data: b.as_ptr().cast_mut().cast(),
                            scales: std::ptr::null(),
                        },
                        b_at: 0,
                        ldb,
                        c: got.as_mut_ptr(),
                        ldc,
                    };
                    // SAFETY: the matrices have the sizes that `p` says, and
                    // the CPU has the vectors of the shape.
                    unsafe {
                        match shape {
                            0 => p.blocks::<MR, NR>(1, &alone),
                            1 => p.blocks::<MR, NR>(3, &threads),
                            2 => p.blocks::<12, 32>(1, &alone),
                            _ => p.blocks::<12, 32>(3, &threads),
                        }
                    }
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert!(bits(&got) == bits(&want), "{m} {n} {k} {ta} {tb} {shape}");
                }
            }
        }
    }
}
