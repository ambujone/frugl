//! Convolutions and their gradients.
//!
//! The three are one computation. A tile holds the sums of `MR` elements of
//! the result, each for `NR` channels. For each `k` in the order of
//! `Op::Conv2d` and its gradients it adds one number, which each element
//! reads at its own place, times `NR` numbers that all of them share. So each
//! sum adds the same products in the same order as the interpreter. The shared
//! numbers are packed first: the filters, or the gradient of the output for
//! the gradient of the filters.

use crate::gemm::{MR, NR, turn};
use frugl_sched::{Conv, ConvOf};
use std::ops::Range;

/// The products that a tile adds before the next one does. What they read
/// fits in the first cache.
const KC: usize = 256;
/// The elements whose sums are kept until they are written. Each channel then
/// gets a run of them.
const GROUP: usize = 8 * MR;
/// Tiles pay from more channels than this on.
const FEW: usize = 3;
/// The numbers that fit in the second cache.
const ROOM: usize = 24576;

/// Adds products to the sums of a tile. Row `r` reads its number for product
/// `l` at `at[l]` after `from[r]`, and the others are at `l * NR` after `w`.
type Kernel = unsafe fn(at: &[isize], from: &[*const f32; MR], w: *const f32, sums: *mut f32);

/// The kernel for this CPU.
fn kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return kernel_avx2;
    }
    kernel_any
}

unsafe fn kernel_any(at: &[isize], from: &[*const f32; MR], w: *const f32, sums: *mut f32) {
    // SAFETY: the caller gives numbers for each product and a whole tile.
    unsafe {
        let sums = &mut *sums.cast::<[[f32; NR]; MR]>();
        let mut s = *sums;
        for (l, &at) in at.iter().enumerate() {
            let w = &*w.add(l * NR).cast::<[f32; NR]>();
            for (s, from) in s.iter_mut().zip(from) {
                let x = *from.offset(at);
                for (s, w) in s.iter_mut().zip(w) {
                    *s += x * w;
                }
            }
        }
        *sums = s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_avx2(at: &[isize], from: &[*const f32; MR], w: *const f32, sums: *mut f32) {
    use std::arch::x86_64::*;
    // SAFETY: the caller gives numbers for each product and a whole tile.
    unsafe {
        let mut s = [[_mm256_setzero_ps(); 2]; MR];
        for (r, s) in s.iter_mut().enumerate() {
            let sums = sums.add(r * NR);
            *s = [_mm256_loadu_ps(sums), _mm256_loadu_ps(sums.add(8))];
        }
        for (l, &at) in at.iter().enumerate() {
            let w = w.add(l * NR);
            let w = [_mm256_loadu_ps(w), _mm256_loadu_ps(w.add(8))];
            for (s, from) in s.iter_mut().zip(from) {
                let x = _mm256_broadcast_ss(&*from.offset(at));
                for (s, w) in s.iter_mut().zip(w) {
                    *s = _mm256_add_ps(*s, _mm256_mul_ps(x, w));
                }
            }
        }
        for (r, s) in s.iter().enumerate() {
            let sums = sums.add(r * NR);
            _mm256_storeu_ps(sums, s[0]);
            _mm256_storeu_ps(sums.add(8), s[1]);
        }
    }
}

/// The sums of some elements of the result.
struct Sums {
    kernel: Kernel,
    /// Where each element starts to read.
    from: Vec<*const f32>,
    sums: Vec<f32>,
}

impl Sums {
    /// Room for `most` elements, a multiple of `MR`.
    fn new(most: usize) -> Sums {
        Sums {
            kernel: kernel(),
            from: Vec::with_capacity(most),
            sums: vec![0.0; most * NR],
        }
    }

    /// Starts the sums of the elements that read from `from` on.
    fn start(&mut self, from: impl Iterator<Item = *const f32>) {
        self.from.clear();
        self.from.extend(from);
        // A last tile that is not full computes an element more than once.
        while !self.from.len().is_multiple_of(MR) {
            self.from.push(self.from[self.from.len() - 1]);
        }
        self.sums[..self.from.len() * NR].fill(0.0);
    }

    /// Adds the products with the packed numbers `w`.
    ///
    /// # Safety
    ///
    /// Each element can read at each place of `at` after its first one.
    unsafe fn add(&mut self, at: &[isize], w: &[f32]) {
        let (from, _) = self.from.as_chunks::<MR>();
        for (at, w) in at.chunks(KC).zip(w.chunks(KC * NR)) {
            assert!(w.len() >= at.len() * NR);
            let (sums, _) = self.sums.as_chunks_mut::<{ MR * NR }>();
            for (from, sums) in from.iter().zip(sums) {
                // SAFETY: the sums are those of a tile, and `w` has the
                // numbers of each product. The caller vouches for the rest.
                unsafe { (self.kernel)(at, from, w.as_ptr(), sums.as_mut_ptr()) }
            }
        }
    }

    /// Writes `chans` channels of `count` elements from `first` on.
    ///
    /// # Safety
    ///
    /// `to` has room for them: a channel is `apart` after the one before and
    /// an element `step`.
    unsafe fn write(
        &self,
        [chans, first, count]: [usize; 3],
        to: *mut f32,
        apart: usize,
        step: usize,
    ) {
        let sums = &self.sums[first * NR..][..count * NR];
        for c in 0..chans {
            let to = to.wrapping_add(c * apart);
            for (i, sums) in sums.as_chunks::<NR>().0.iter().enumerate() {
                // SAFETY: as the caller says.
                unsafe { *to.add(i * step) = sums[c] };
            }
        }
    }
}

/// Packs `chans` channels, `apart` numbers from each other, in rows of `NR`
/// and gives each row the place of `at` in its channel. Channels that there
/// are not are 0.
fn pack(from: &[f32], apart: usize, chans: usize, at: &[usize], to: &mut [f32]) {
    to.fill(0.0);
    for c in 0..chans {
        for (row, at) in to.as_chunks_mut::<NR>().0.iter_mut().zip(at) {
            row[c] = from[c * apart + at];
        }
    }
}

/// Whether tiles compute `c` with the filters `f`. They do not pay for a few
/// channels of the result, and the zeros that [`input`] puts around the
/// gradient would add a NaN for filters that are not finite.
pub fn tiled(c: &Conv, f: &[f32]) -> bool {
    match c.of {
        ConvOf::Output => c.w[0] > FEW,
        ConvOf::Input => c.w[1] > FEW && f.iter().all(|f| f.is_finite()),
        ConvOf::Weight => c.elems()[2] > 2 * NR,
    }
}

/// Packs the filters `f` for all threads, which read them from `room`.
pub fn pack_filters(c: &Conv, f: &[f32], room: &mut [f32]) {
    let [filters, chans, kh, kw] = c.w;
    if c.of == ConvOf::Output {
        let each = chans * kh * kw;
        let in_order: Vec<usize> = (0..each).collect();
        // The room may have more, since it is for vectors of 16 numbers.
        let blocks = room.chunks_exact_mut(each * NR);
        for (o, to) in (0..filters).step_by(NR).zip(blocks) {
            pack(&f[o * each..], each, NR.min(filters - o), &in_order, to);
        }
        return;
    }
    let mut rest = room;
    for class in classes(c) {
        let of: Vec<usize> = (class.reads(c))
            .map(|(o, p, q)| (o * chans * kh + p) * kw + q)
            .collect();
        for ch in (0..chans).step_by(NR) {
            let to = rest.split_off_mut(..of.len() * NR).expect("room for all");
            let from = &f[ch * kh * kw..];
            pack(from, kh * kw, NR.min(chans - ch), &of, to);
        }
    }
}

/// The parts of a convolution that `threads` threads may split: the rows of
/// the images of the result, or some elements of `NR` filters each.
pub fn parts(c: &Conv, tiled: bool, threads: usize) -> usize {
    match c.of {
        _ if !tiled => plain_parts(c),
        ConvOf::Weight => c.w[0].div_ceil(NR) * pieces(c, threads),
        ConvOf::Output => c.x[0] * c.y()[2],
        ConvOf::Input => c.x[0] * c.x[2],
    }
}

/// The parts without tiles: the images, or the filters for their gradient.
fn plain_parts(c: &Conv) -> usize {
    match c.of {
        ConvOf::Weight => c.w[0],
        ConvOf::Output | ConvOf::Input => c.x[0],
    }
}

/// The parts of a block of filters. Each one packs the gradient of the output
/// for itself, so there are only as many as the threads need.
fn pieces(c: &Conv, threads: usize) -> usize {
    let elems: usize = c.w[1..].iter().product();
    (threads.div_ceil(c.w[0].div_ceil(NR))).clamp(1, elems.div_ceil(MR).max(1))
}

/// Computes the parts `lo..hi` of `c`, of as many as `threads` threads split.
///
/// # Safety
///
/// `args` and `out` are where the elements of the args and of the result of
/// `c` start, and no other thread uses these parts of the result. `room` has
/// the packed filters if `c` reads any and is `tiled`.
pub unsafe fn run(
    c: &Conv,
    tiled: bool,
    threads: usize,
    [a, b, room]: [*const f32; 3],
    out: *mut f32,
    (lo, hi): (usize, usize),
) {
    // SAFETY: the caller keeps the rules of the three.
    unsafe {
        match c.of {
            _ if !tiled => plain(c, [a, b], out, (lo, hi)),
            ConvOf::Output => output(c, a, room, out, lo..hi),
            ConvOf::Input => input(c, a, room, out, lo..hi),
            ConvOf::Weight => {
                let (pieces, elems) = (pieces(c, threads), c.w[1..].iter().product::<usize>());
                for part in lo..hi {
                    let (block, k) = (part / pieces, part % pieces);
                    let tile = |k: usize| elems.min(elems.div_ceil(MR) * k / pieces * MR);
                    weight(c, a, b, out, block * NR, tile(k)..tile(k + 1));
                }
            }
        }
    }
}

/// What `row` says for the row of each place in `range`, with the column. A row
/// has `wide` places.
fn by_row<T: Copy>(
    range: Range<usize>,
    wide: usize,
    row: impl Fn(usize) -> T,
) -> impl Iterator<Item = (T, usize)> {
    let (mut r, mut col) = (range.start / wide, range.start % wide);
    let mut now = row(r);
    range.map(move |_| {
        if col == wide {
            (r, col) = (r + 1, 0);
            now = row(r);
        }
        col += 1;
        (now, col - 1)
    })
}

/// Computes rows of all images of the result one after the other.
unsafe fn output(c: &Conv, x: *const f32, room: *const f32, out: *mut f32, rows: Range<usize>) {
    let ([_, chans, h, w], [filters, _, kh, kw], [_, _, oh, ow]) = (c.x, c.w, c.y());
    // SAFETY: the room has these elements.
    let packed = unsafe { std::slice::from_raw_parts(room, c.room_elems()) };
    let each = chans * kh * kw;
    let at: Vec<isize> = (0..each)
        .map(|k| (k / (kh * kw) * h * w + k / kw % kh * w + k % kw) as isize)
        .collect();
    let mut sums = Sums::new(GROUP);
    // The places whose pixels fit in the cache run for one block of filters
    // after the other.
    let near = (ROOM / (chans * c.stride * c.stride * GROUP).max(1)).max(1) * GROUP;
    let places = rows.start * ow..rows.end * ow;
    for near in steps(places, near) {
        for o in (0..filters).step_by(NR) {
            for group in steps(near.clone(), GROUP) {
                // SAFETY: each place of the result reads a whole filter in its
                // image, and the caller gives these places to one thread.
                unsafe {
                    let row = |r: usize| x.add((r / oh * chans * h + r % oh * c.stride) * w);
                    let from = by_row(group.clone(), ow, row);
                    sums.start(from.map(|(row, col)| row.add(col * c.stride)));
                    sums.add(&at, &packed[o * each..]);
                    let mut i = group.start;
                    while i < group.end {
                        let (image, place) = (i / (oh * ow), i % (oh * ow));
                        let count = (group.end - i).min(oh * ow - place);
                        let to = out.add((image * filters + o) * oh * ow + place);
                        let what = [NR.min(filters - o), i - group.start, count];
                        sums.write(what, to, oh * ow, 1);
                        i += count;
                    }
                }
            }
        }
    }
}

/// `range` in pieces of `by`.
fn steps(range: Range<usize>, by: usize) -> impl Iterator<Item = Range<usize>> {
    let end = range.end;
    range.step_by(by).map(move |i| i..end.min(i + by))
}

/// The elements of the gradient of the input that read the same elements of
/// the filters: those of the rows `p0`, `p0 + stride` and so on, and of the
/// same columns from `q0` on.
struct Class {
    p0: usize,
    q0: usize,
}

impl Class {
    /// The filter, row and column of each number that they read.
    fn reads(&self, c: &Conv) -> impl Iterator<Item = (usize, usize, usize)> {
        let ([filters, _, kh, kw], s, p0, q0) = (c.w, c.stride, self.p0, self.q0);
        let rows = (0..filters).flat_map(move |o| (p0..kh).step_by(s).map(move |p| (o, p)));
        rows.flat_map(move |(o, p)| (q0..kw).step_by(s).map(move |q| (o, p, q)))
    }
}

/// The classes in the order in which the room has their filters.
fn classes(c: &Conv) -> impl Iterator<Item = Class> {
    let [rows, cols] = [c.x[2], c.x[3]].map(|n| c.stride.min(n));
    (0..rows).flat_map(move |p0| (0..cols).map(move |q0| Class { p0, q0 }))
}

/// Computes rows of the gradient of the input, all images one after the other.
unsafe fn input(c: &Conv, dy: *const f32, room: *const f32, out: *mut f32, rows: Range<usize>) {
    let ([_, chans, h, w], [filters, _, kh, kw], [_, _, oh, ow]) = (c.x, c.w, c.y());
    let s = c.stride;
    let images = (rows.start / h..rows.end.div_ceil(h)).map(|n| {
        let rows = rows.start.max(n * h) - n * h..rows.end.min(n * h + h) - n * h;
        // SAFETY: the args and the result have these elements.
        unsafe {
            let dy = dy.add(n * filters * oh * ow);
            let dy = std::slice::from_raw_parts(dy, filters * oh * ow);
            (rows, dy, out.add(n * chans * h * w))
        }
    });
    // SAFETY: as above.
    let mut room = unsafe { std::slice::from_raw_parts(room, c.room_elems()) };
    // The gradient of the output gets zeros above and left of it.
    let (top, left) = ((kh - 1) / s, (kw - 1) / s);
    let cols = left + w.div_ceil(s);
    // Of each number that a class reads, the filter and how far before the
    // first one in it the gradient of the output is that it belongs to.
    let mut all = Vec::new();
    for class in classes(c) {
        let at: Vec<(usize, isize)> = (class.reads(c))
            .map(|(o, p, q)| (o, (p / s * cols + q / s) as isize))
            .collect();
        let (packed, rest) = room.split_at(chans.next_multiple_of(NR) * at.len());
        room = rest;
        all.push((class, at, packed));
    }
    let (mut sums, mut near, mut at) = (Sums::new(GROUP), Vec::new(), Vec::new());
    let band = (ROOM / (filters * cols).max(1)).saturating_sub(top);
    let band = band.max(2 * top + 4) * s;
    for (rows, dy, out) in images {
        for band in steps(rows, band) {
            // Row 0 of a plane of `near` is row `first - top` of the gradient.
            let first = band.start / s;
            let high = top + (band.end - 1) / s - first + 1;
            near.clear();
            near.resize(filters * high * cols, 0f32);
            for (o, near) in near.chunks_exact_mut(high * cols).enumerate() {
                for (i, near) in near.chunks_exact_mut(cols).enumerate() {
                    if first + i >= top && first + i - top < oh {
                        let from = (o * oh + first + i - top) * ow;
                        near[left..left + ow].copy_from_slice(&dy[from..from + ow]);
                    }
                }
            }
            for (class, before, packed) in &all {
                let plane = (high * cols) as isize;
                at.clear();
                at.extend(
                    before
                        .iter()
                        .map(|&(o, before)| o as isize * plane - before),
                );
                let wide = (w - class.q0).div_ceil(s);
                // The first row of the class in the band and its elements there.
                let r0 = band.start + (class.p0 + s - band.start % s) % s;
                let count = band.end.saturating_sub(r0).div_ceil(s) * wide;
                for (ch, group) in (0..chans)
                    .step_by(NR)
                    .flat_map(|ch| steps(0..count, GROUP).map(move |group| (ch, group)))
                {
                    // SAFETY: with the zeros, each element reads all numbers of
                    // its class in `near`. The caller gives these rows of the
                    // result to one thread.
                    unsafe {
                        let row = |r| near.as_ptr().add((top + r0 / s - first + r) * cols + left);
                        let from = by_row(group.clone(), wide, row);
                        sums.start(from.map(|(row, col)| row.add(col)));
                        sums.add(&at, &packed[ch * at.len()..]);
                        let mut i = group.start;
                        while i < group.end {
                            let n = (group.end - i).min(wide - i % wide);
                            let row = (r0 + i / wide * s) * w + class.q0 + i % wide * s;
                            let what = [NR.min(chans - ch), i - group.start, n];
                            sums.write(what, out.add(ch * h * w + row), h * w, s);
                            i += n;
                        }
                    }
                }
            }
        }
    }
}

/// Computes the elements `elems` of up to `NR` filters from `o` on, for their
/// gradient.
unsafe fn weight(
    c: &Conv,
    dy: *const f32,
    x: *const f32,
    out: *mut f32,
    o: usize,
    elems: Range<usize>,
) {
    let ([images, chans, h, w], [filters, _, kh, kw], [_, _, oh, ow]) = (c.x, c.w, c.y());
    let most = ROOM / 2 / NR / MR * MR;
    let mut sums = Sums::new(most);
    let mut at = Vec::with_capacity(most);
    // The channels that there are not stay 0.
    let (mut packed, wide) = (vec![0f32; most * NR], NR.min(filters - o));
    for group in steps(elems, most) {
        // SAFETY: each element of a filter reads the pixels under it in each
        // image, and the caller gives these elements to one thread.
        unsafe {
            sums.start(group.clone().map(|e| {
                let (ch, p, q) = (e / (kh * kw), e / kw % kh, e % kw);
                x.add((ch * h + p) * w + q)
            }));
            for image in 0..images {
                for places in steps(0..oh * ow, most) {
                    let from = dy.add((image * filters + o) * oh * ow);
                    let size = [wide, places.len()];
                    turn(
                        from.add(places.start),
                        oh * ow,
                        size,
                        packed.as_mut_ptr(),
                        NR,
                    );
                    let row = |r| (image * chans * h + r * c.stride) * w;
                    at.clear();
                    at.extend(
                        by_row(places, ow, row).map(|(row, col)| (row + col * c.stride) as isize),
                    );
                    sums.add(&at, &packed);
                }
            }
            let to = out.add(o * chans * kh * kw + group.start);
            sums.write([wide, 0, group.len()], to, chans * kh * kw, 1);
        }
    }
}

/// Computes the parts `lo..hi` of `c` without tiles, a line of an image after
/// the other.
unsafe fn plain(c: &Conv, args: [*const f32; 2], out: *mut f32, (lo, hi): (usize, usize)) {
    let ([images, chans, h, w], [filters, _, kh, kw], [_, _, oh, ow]) = (c.x, c.w, c.y());
    let (images, filters) = match c.of {
        ConvOf::Weight => (0..images, lo..hi),
        ConvOf::Output | ConvOf::Input => (lo..hi, 0..filters),
    };
    let (part, all) = (c.elems()[2] / plain_parts(c), c.stride);
    // SAFETY: the result has `part` elements in each part. Each index below
    // is one of a place in the shapes of the convolution.
    unsafe {
        std::slice::from_raw_parts_mut(out.add(lo * part), (hi - lo) * part).fill(0.0);
        for n in images {
            for o in filters.clone() {
                for ch in 0..chans {
                    let filter = (o * chans + ch) * kh * kw;
                    let plane = (n * chans + ch) * h * w;
                    let y = (n * c.w[0] + o) * oh * ow;
                    for pq in 0..kh * kw {
                        let (p, q, f) = (pq / kw, pq % kw, filter + pq);
                        for i in 0..oh {
                            let x = plane + (i * all + p) * w + q;
                            let y = y + i * ow;
                            line(c.of, all, ow, args, out, [x, f, y]);
                        }
                    }
                }
            }
        }
    }
}

/// Adds the products of one element of a filter with a line of `n` places,
/// where the elements of the input, the filter and the output start at `at`.
#[inline(always)]
unsafe fn line(
    of: ConvOf,
    stride: usize,
    n: usize,
    [a, b]: [*const f32; 2],
    out: *mut f32,
    at: [usize; 3],
) {
    let [x, f, y] = at;
    // SAFETY: as in `plain`.
    unsafe {
        match of {
            ConvOf::Output => {
                let f = *b.add(f);
                for j in 0..n {
                    *out.add(y + j) += *a.add(x + j * stride) * f;
                }
            }
            ConvOf::Input => {
                let f = *b.add(f);
                for j in 0..n {
                    *out.add(x + j * stride) += *a.add(y + j) * f;
                }
            }
            ConvOf::Weight => {
                let mut sum = *out.add(f);
                for j in 0..n {
                    sum += *a.add(y + j) * *b.add(x + j * stride);
                }
                *out.add(f) = sum;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole programs only use the kernel that this CPU likes best.
    #[test]
    fn every_kernel_adds_the_same_products() {
        let kernels = [
            Some(kernel_any as Kernel),
            #[cfg(target_arch = "x86_64")]
            std::arch::is_x86_feature_detected!("avx2").then_some(kernel_avx2),
        ];
        let number = |k: usize| (k * 7919 % 1000) as f32 / 300.0 - 1.7;
        let x: Vec<f32> = (0..200).map(number).collect();
        for len in [0, 1, 2, 37] {
            let at: Vec<isize> = (0..len).map(|l| l as isize * 23 % 60).collect();
            let from = std::array::from_fn(|r| &raw const x[r * r % 131]);
            let w: Vec<f32> = (0..len * NR).map(|k| number(k + 500)).collect();
            let start: Vec<f32> = (0..MR * NR).map(|k| number(k + 90)).collect();
            for (n, kernel) in kernels.iter().flatten().enumerate() {
                let mut want = start.clone();
                for (k, s) in want.iter_mut().enumerate() {
                    for (l, &at) in at.iter().enumerate() {
                        let (r, w) = (k / NR, w[l * NR + k % NR]);
                        *s += x[r * r % 131 + at as usize] * w;
                    }
                }
                let mut got = start.clone();
                // SAFETY: each place lies in `x`, there are numbers for each
                // product and the sums are those of a tile.
                unsafe { kernel(&at, &from, w.as_ptr(), got.as_mut_ptr()) };
                assert!(got == want, "kernel {n} with {len} products");
            }
        }
    }
}
