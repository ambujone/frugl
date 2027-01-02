//! Weights quantized in blocks, as `DType::Q8`, `DType::Q4`,
//! `DType::Ternary` and `DType::Fp4` store them.
//!
//! Each block of [`QBLOCK`] values gets one bf16 scale. For q8 the scale is
//! the largest magnitude in the block over 127, so the codes run from -127
//! to 127. For q4 it is the value of largest magnitude over -8: that value
//! gets code -8 exactly and the others codes from -8 to 7, which uses all
//! 16 codes. Each code is the value over the scale rounded to the nearest
//! integer, ties away from zero, and clamped to the range. The scale is
//! rounded to bf16 before the codes are computed, so every value is off by
//! at most half a scale. The one exception is q4: a value of the other
//! sign than the largest one gets at most code 7, so it is off by up to a
//! whole scale, as in llama.cpp's Q4_0. Quantizing the values that codes
//! and scales hold gives the same codes and scales again.
//!
//! A ternary block has 128 values and the scale is their largest magnitude
//! in f16. It is for weights that are ternary already, whose values it keeps
//! exactly.
//!
//! The codes of fp4 stand for 0, 1, 2, 3, 4, 6, 8 and 12 with a sign, twice the
//! values of MXFP4, and the scale is a power of two. A value gets the nearest
//! of them, the larger magnitude on a tie. The scale is the smallest one with
//! which the largest magnitude of the block is nearer to 12 than to the next
//! number in that row, 16. So it is less than 14 times the scale, and one
//! from 12 to 14 times becomes 12. The bound is not 12, because then a block
//! whose largest value is 6.5 times the scale would get 6 as its largest
//! code, and the same values quantized again would get half the scale and
//! other bytes. A block that MXFP4 holds comes back exactly for each largest
//! code: 1, 2, 3, 4 and 6 are 8 or 12 with a smaller power of two and the
//! codes below them are still there. The smallest scale is that of bf16,
//! 2^-133, and the largest 2^124, with which 12 fits in f32. As in q4 a block
//! with an infinity gets the scale infinity and codes of 0, so it reads as
//! NaN.
//!
//! The C runtime's `frugl_q_store` computes the same bits, for params
//! that a model initializes itself.

use crate::float::{to_bf16, to_f16};
use frugl_ir::{DType, QBLOCK, TINY, fp4_code};

/// The bytes of a tensor of the quantized `dtype` that holds `x`, as the
/// arena keeps it: the codes, then the scales. `x.len()` is a multiple of
/// [`DType::block`].
pub fn quantize(dtype: DType, x: &[f32]) -> Vec<u8> {
    let mut out = vec![0; dtype.bytes(x.len()) as usize];
    let (codes, scales) = out.split_at_mut(dtype.code_bytes(x.len()) as usize);
    quantize_into(dtype, x, codes, scales);
    out
}

/// Quantizes `x` into the codes and scales of its blocks. `x` may be part
/// of a tensor, starting at a block, and `codes` and `scales` are then
/// the parts of the tensor's codes and scales that its blocks own.
pub fn quantize_into(dtype: DType, x: &[f32], codes: &mut [u8], scales: &mut [u8]) {
    assert!(
        x.len().is_multiple_of(dtype.block()),
        "{dtype} needs whole blocks"
    );
    if dtype == DType::Ternary {
        const VALUES: usize = 128;
        let blocks = x
            .as_chunks::<VALUES>()
            .0
            .iter()
            .zip(scales.as_chunks_mut().0);
        for ((b, scale), codes) in blocks.zip(codes.as_chunks_mut::<{ VALUES / 4 }>().0) {
            let (bits, q) = ternary(b);
            *scale = bits.to_ne_bytes();
            *codes = std::array::from_fn(|j| (0..4).fold(0, |c, k| c | q[4 * j + k] << (2 * k)));
        }
        return;
    }
    let blocks = x.as_chunks().0.iter().zip(scales.as_chunks_mut().0);
    let block = |(b, scale): (_, &mut [u8; 2])| {
        let (bits, q) = block(dtype, b);
        *scale = bits.to_ne_bytes();
        q
    };
    if dtype == DType::Q8 {
        for (at, c) in blocks.zip(codes.as_chunks_mut::<QBLOCK>().0) {
            *c = block(at).map(|q| q as u8);
        }
        return;
    }
    const HALF: usize = QBLOCK / 2;
    // The code of zero: q4 stores its codes plus 8 and fp4 as they are.
    let zero = if dtype == DType::Fp4 { 0 } else { 8 };
    for (at, c) in blocks.zip(codes.as_chunks_mut::<HALF>().0) {
        let q = block(at);
        *c = std::array::from_fn(|j| ((q[j] + zero) | (q[j + HALF] + zero) << 4) as u8);
    }
}

/// The f16 scale and the codes plus 1 of one ternary block.
fn ternary(b: &[f32; 128]) -> (u16, [u8; 128]) {
    let bits = to_f16(largest(b));
    let half = f16_to_f32(bits) / 2.0;
    // No value of a block of zeros is above 0, and none is with a NaN.
    let code = |x: f32| 1 + u8::from(x > half) - u8::from(x < -half);
    (bits, b.map(code))
}

/// The bf16 scale and the codes of one block, for fp4 as the 4 bits that it
/// stores.
fn block(dtype: DType, b: &[f32; QBLOCK]) -> (u16, [i32; QBLOCK]) {
    let most = largest(b);
    let (top, lo, hi) = match dtype {
        DType::Q8 => (most / 127.0, -127.0, 127.0),
        // The value of largest magnitude, the first of them on a tie.
        DType::Q4 => {
            let first = b.iter().find(|x| x.abs() == most);
            (first.map_or(0.0, |x| x / -8.0), -8.0, 7.0)
        }
        DType::Fp4 => return fp4_block(b, most),
        d => panic!("{d} is not quantized"),
    };
    let bits = to_bf16(top);
    match bf16(bits) {
        // The first layers of some models have many weights so close to 0.
        s if s.abs() < TINY => (0, [0; QBLOCK]),
        s => (bits, codes(b, s, lo, hi)),
    }
}

/// As [`block`] for fp4, whose largest magnitude is `most`.
fn fp4_block(b: &[f32; QBLOCK], most: f32) -> (u16, [i32; QBLOCK]) {
    let bits = fp4_scale(most);
    let s = bf16(bits);
    // Half the smallest scale is where values stop to round to 0.
    if most < 0.5 * s || !s.is_finite() {
        return (if s.is_finite() { 0 } else { bits }, [0; QBLOCK]);
    }
    // The middles between the magnitudes, from which on a value gets the
    // larger one.
    const MIDDLES: [f32; 7] = [0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0];
    let mut q = [0; QBLOCK];
    for (q, x) in q.iter_mut().zip(b) {
        let x = x / s;
        // NaN is above no middle, so it gets 0.
        let n: i32 = MIDDLES.iter().map(|&m| i32::from(x.abs() >= m)).sum();
        // Zero has no sign, so that quantizing it again gives the same bits.
        *q = n | i32::from(x <= -MIDDLES[0]) << 3;
    }
    (bits, q)
}

/// The bits in bf16 of the smallest power of two `s` with `14 * s > most`,
/// from 2^-133 to 2^124, or infinity for infinity.
fn fp4_scale(most: f32) -> u16 {
    if most == f32::INFINITY {
        return to_bf16(most);
    }
    // Times 2^32 a small number has no exponent of 0.
    let (x, up) = match most < 1.0 {
        true => (most * 4_294_967_296.0, 32),
        false => (most, 0),
    };
    // With `most` from 1.75 * 2^e on the sum carries into the exponent. Then
    // 14 * 2^(e - 3) is too small.
    let e = ((x.to_bits() + 0x20_0000) >> 23) as i32 - up - 3;
    match e {
        1.. => (e.min(251) << 7) as u16,
        // Below 2^-126 a bf16 has 7 bits and no exponent.
        _ => 0x80 >> (1 - e).min(7),
    }
}

/// The largest magnitude in `b`, or 0 if it has only NaN.
fn largest(b: &[f32]) -> f32 {
    // The compiler takes the largest of eight lanes at once.
    let mut most = [0f32; 8];
    for eight in b.as_chunks::<8>().0 {
        for (m, x) in most.iter_mut().zip(eight) {
            *m = if x.abs() > *m { x.abs() } else { *m };
        }
    }
    most.into_iter().fold(0.0, f32::max)
}

/// Each value of `b` over `s`, rounded to the nearest integer, ties away from
/// zero, and clamped to `lo` and `hi`. NaN gets 0.
fn codes(b: &[f32; QBLOCK], s: f32, lo: f32, hi: f32) -> [i32; QBLOCK] {
    // `f32::round` is a call for each value on the processors that the build
    // is for. Next to this number an f32 holds only integers, and its lowest
    // bits count them. So the loop has no call and no branch, and the compiler
    // makes it take several values at once.
    const LARGE: f32 = 12_582_912.0;
    let mut q = [0; QBLOCK];
    for (q, x) in q.iter_mut().zip(b) {
        let x = x / s;
        let x = if x < lo { lo } else { x };
        let x = if x > hi { hi } else { x };
        let x = if x.is_nan() { 0.0 } else { x };
        // The sum rounds ties to even. What is left of `x` is exact and shows
        // a tie that went toward zero.
        let left = x - ((x + LARGE) - LARGE);
        let (up, down) = ((left == 0.5) & (x > 0.0), (left == -0.5) & (x < 0.0));
        let even = (x + LARGE).to_bits() as i32 - LARGE.to_bits() as i32;
        *q = even + i32::from(up) - i32::from(down);
    }
    q
}

/// The value with these bits in f16.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let (exp, frac) = (u32::from(h >> 10 & 0x1f), u32::from(h & 0x3ff));
    match exp {
        // Zeros and subnormal numbers count in 2^-24, which f32 holds.
        0 => f32::from_bits(sign | (frac as f32 / 16_777_216.0).to_bits()),
        0x1f => f32::from_bits(sign | 0x7f80_0000 | frac << 13),
        _ => f32::from_bits(sign | (exp + 127 - 15) << 23 | frac << 13),
    }
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The values that `bytes`, a tensor of `elems` values of `dtype` as
/// [`quantize`] makes it, holds: each code times its block's scale, in
/// f32.
pub fn dequantize(dtype: DType, bytes: &[u8], elems: usize) -> Vec<f32> {
    let (codes, scales) = bytes.split_at(dtype.code_bytes(elems) as usize);
    let per = dtype.code_bytes(dtype.block()) as usize;
    let mut out = Vec::with_capacity(elems);
    for (c, s) in codes.chunks(per).zip(scales.chunks(2)) {
        let bits = u16::from_ne_bytes([s[0], s[1]]);
        let s = bf16(bits);
        match dtype {
            DType::Ternary => {
                let s = f16_to_f32(bits);
                let codes = c.iter().flat_map(|c| [0, 2, 4, 6].map(|k| c >> k & 3));
                out.extend(codes.map(|q| (q as i32 - 1) as f32 * s));
            }
            DType::Q8 => out.extend(c.iter().map(|&c| c as i8 as f32 * s)),
            DType::Fp4 => {
                out.extend(c.iter().map(|&c| fp4_code(c & 15) as f32 * s));
                out.extend(c.iter().map(|&c| fp4_code(c >> 4) as f32 * s));
            }
            _ => {
                out.extend(c.iter().map(|&c| ((c & 15) as i32 - 8) as f32 * s));
                out.extend(c.iter().map(|&c| ((c >> 4) as i32 - 8) as f32 * s));
            }
        }
    }
    out
}

/// `x` rounded to values that a tensor of `dtype` holds. A quantized
/// dtype rounds by blocks, so `x` holds whole blocks.
pub fn round_values<F: crate::Float>(dtype: DType, x: Vec<F>) -> Vec<F> {
    F::round_values(dtype, x)
}

pub(crate) fn rounded<F: crate::Float>(dtype: DType, x: Vec<F>) -> Vec<F> {
    if !dtype.is_quantized() {
        return x.into_iter().map(|v| crate::round_to(dtype, v)).collect();
    }
    let f: Vec<f32> = x.iter().map(|v| v.to_f64() as f32).collect();
    let q = quantize(dtype, &f);
    let v = dequantize(dtype, &q, f.len());
    v.into_iter().map(|v| F::from_f64(v as f64)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64 values over several orders of magnitude, with both signs.
    fn values() -> Vec<f32> {
        (0..64)
            .map(|i| {
                let x = ((i * 37 % 64) as f32 - 31.5) / 9.0;
                x * x * x * if i < 32 { 0.01 } else { 3.0 }
            })
            .collect()
    }

    /// Each value is off by at most half its block's scale, and the scale
    /// is that of the largest magnitude. In q4 a value that code 7 caps is
    /// off by up to a whole scale: block 0 holds -0.42875 first and then
    /// 0.42875, which becomes 7/8 of it.
    #[test]
    fn values_round_within_half_a_step() {
        for (dtype, levels) in [(DType::Q8, 127.0), (DType::Q4, 8.0)] {
            let x = values();
            let q = quantize(dtype, &x);
            assert_eq!(q.len() as u64, dtype.bytes(64));
            let y = dequantize(dtype, &q, 64);
            for (k, (xb, yb)) in x.chunks(QBLOCK).zip(y.chunks(QBLOCK)).enumerate() {
                let top = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
                let step = top / levels;
                for (a, b) in xb.iter().zip(yb) {
                    let capped = dtype == DType::Q4
                        && (b.abs() - 7.0 * step).abs() <= 0.02 * step
                        && a.abs() > b.abs();
                    let off = if capped { 1.002 } else { 0.502 };
                    assert!((a - b).abs() <= off * step, "{dtype} block {k}: {a} {b}");
                }
                // The largest value is the one that the scale fits.
                let at = xb.iter().position(|v| v.abs() == top).unwrap();
                assert!((yb[at] - xb[at]).abs() <= top / 256.0, "{dtype} block {k}");
            }
        }
        // The cap is reached in this data, so the exception is tested.
        let (x, y) = (values(), round_values(DType::Q4, values()));
        assert!(
            x[19] > 0.428 && (y[19] - 0.376).abs() < 0.001,
            "{} {}",
            x[19],
            y[19]
        );
    }

    /// The codes are those of `round`, also for ties, for the numbers next to
    /// them, for infinities and for NaN.
    #[test]
    fn codes_round_ties_away_from_zero() {
        let mut blocks: Vec<[f32; QBLOCK]> = Vec::new();
        for top in [8.0f32, -8.0, 127.0, 254.0, -1e-3, 3e-41, 1e-45, 0.0] {
            let step = top / if top.abs() < 100.0 { 16.0 } else { 254.0 };
            for from in (-256..256).step_by(QBLOCK - 1) {
                let mut b: [f32; QBLOCK] = std::array::from_fn(|i| {
                    let x = (from + i as i32) as f32 * step;
                    let x = [x, x.next_up(), x.next_down()][i % 3];
                    if x.abs() > top.abs() { -top } else { x }
                });
                b[from.rem_euclid(QBLOCK as i32) as usize] = top;
                blocks.push(b);
                b[3] = f32::NAN;
                b[4] = f32::from_bits(0xffc0_0123);
                blocks.push(b);
                b[5] = f32::NEG_INFINITY;
                blocks.push(b);
            }
        }
        blocks.push([f32::NAN; QBLOCK]);
        for b in &blocks {
            let top = (b.iter()).fold(0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
            for (dtype, top, lo, hi) in [
                (DType::Q8, top.abs() / 127.0, -127.0, 127.0),
                (DType::Q4, top / -8.0, -8.0, 7.0),
            ] {
                let s = bf16(to_bf16(top));
                let code = |x: f32| match s == 0.0 {
                    true => 0,
                    false => (x / s).round().clamp(lo, hi) as i32,
                };
                let (bits, q) = block(dtype, b);
                assert_eq!(bf16(bits), s, "{dtype} {b:?}");
                assert_eq!(q, b.map(code), "{dtype} {b:?}");
            }
        }
    }

    /// Blocks of fp4 for the edges: each largest magnitude next to a middle
    /// of two codes, numbers that f32 and bf16 hold with few bits, the largest
    /// ones, NaN and infinities.
    fn fp4_edges() -> Vec<[f32; QBLOCK]> {
        let two = |e: i32| 2f64.powi(e);
        let mut blocks = Vec::new();
        for e in (-149..=127).filter(|e| e % 16 == 0 || *e < -120 || *e > 120) {
            for m in 8..16 {
                let top = (m as f64 / 8.0 * two(e)) as f32;
                for top in [top.next_down(), top, top.next_up()] {
                    if !top.is_finite() {
                        continue;
                    }
                    let mut b: [f32; QBLOCK] = std::array::from_fn(|i| {
                        let x = top * (i as f32 / 28.0).min(1.0);
                        if i % 3 == 0 { -x } else { x }
                    });
                    blocks.push(b);
                    b[7] = f32::NAN;
                    b[8] = -0.0;
                    blocks.push(b);
                }
            }
        }
        for x in [
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -0.0,
        ] {
            let mut b = [1.0; QBLOCK];
            b[21] = x;
            blocks.extend([b, [x; QBLOCK]]);
        }
        blocks
    }

    /// The bytes of a block of MXFP4 with the scale `s`, half that of MXFP4,
    /// are the codes that `code` gives. A block of zeros has the scale 0.
    #[test]
    fn fp4_holds_every_block_of_mxfp4() {
        // For each largest code, with either sign, the block has every code up
        // to it with both signs.
        for top in 0..8u8 {
            for sign in [0, 8] {
                let codes: [u8; QBLOCK] = std::array::from_fn(|i| match i {
                    17 => top | sign,
                    _ => (i as u8 % (top + 1)) | (i as u8 / 8 % 2 * 8),
                });
                for e in [-133, -130, -127, -126, -20, -1, 0, 1, 60, 123] {
                    let s = 2f64.powi(e) as f32;
                    let x = codes.map(|n| fp4_code(n) as f32 * s);
                    let q = quantize(DType::Fp4, &x);
                    let y = dequantize(DType::Fp4, &q, QBLOCK);
                    // The numbers and not their bits, since -0 becomes +0.
                    assert_eq!(y, x, "largest code {top}, scale 2^{e}");
                }
            }
        }
    }

    /// The scale and the codes by their definition, in f64. The values that
    /// come out are finite unless the block has an infinity.
    #[test]
    fn fp4_takes_the_nearest_code() {
        let codes = |s: f64, x: f32| {
            let far = |n: &u8| (x.abs() as f64 - frugl_ir::FP4[*n as usize] as f64 * s).abs();
            let near = (0..8u8).rev().min_by(|a, b| far(a).total_cmp(&far(b)));
            match near.unwrap() {
                0 => 0,
                _ if x.is_nan() => 0,
                n => n as i32 | i32::from(x < 0.0) << 3,
            }
        };
        let own = values().as_chunks().0.to_vec();
        for b in fp4_edges().iter().chain(&own) {
            let most = b.iter().fold(0f64, |m, x| m.max(x.abs() as f64));
            let (bits, q) = block(DType::Fp4, b);
            if most == f64::INFINITY {
                assert_eq!((bf16(bits), q), (f32::INFINITY, [0; QBLOCK]));
                continue;
            }
            let s = (-133..124).map(|e| 2f64.powi(e)).find(|s| 14.0 * s > most);
            let s = s.unwrap_or(2f64.powi(124));
            assert_eq!(q, b.map(|x| codes(s, x)), "{b:?}");
            let held = if q == [0; QBLOCK] { 0.0 } else { s };
            assert_eq!(bf16(bits) as f64, held, "{b:?}");
            let y = dequantize(DType::Fp4, &quantize(DType::Fp4, b), QBLOCK);
            assert!(y.iter().all(|y| y.is_finite()), "{b:?}");
        }
    }

    /// Each magnitude of fp4 is the one that its 4 bits name.
    #[test]
    fn fp4_codes() {
        for n in 0..16u8 {
            let v = frugl_ir::FP4[n as usize & 7];
            assert_eq!(fp4_code(n), if n < 8 { v } else { -v });
        }
    }

    /// Quantizing again gives the same bytes, so values that went through
    /// a quantized tensor keep their bits.
    #[test]
    fn quantizing_held_values_keeps_them() {
        for b in fp4_edges() {
            let q = quantize(DType::Fp4, &b);
            if b.iter().all(|x| !x.is_infinite()) {
                let y = dequantize(DType::Fp4, &q, QBLOCK);
                assert_eq!(quantize(DType::Fp4, &y), q, "{b:?}");
            }
        }
        for dtype in [DType::Q8, DType::Q4, DType::Fp4] {
            let q = quantize(dtype, &values());
            let y = dequantize(dtype, &q, 64);
            assert_eq!(quantize(dtype, &y), q, "{dtype}");
        }
    }

    /// Ternary weights keep their bits, whatever their scale, and -0 becomes
    /// what a code of 0 gives. The first value is in the lowest bits.
    #[test]
    fn ternary_weights_are_exact() {
        let scales = [1.0f32, 0.017, 65504.0, 6e-8, 0.0];
        let x: Vec<f32> = (scales.iter())
            .flat_map(|&s| {
                let s = f16_to_f32(to_f16(s));
                (0..128).map(move |i| ((i * 7 + i / 5) % 3 - 1) as f32 * s)
            })
            .collect();
        let q = quantize(DType::Ternary, &x);
        assert_eq!(q.len(), 5 * 34);
        assert_eq!(q.len() as u64, DType::Ternary.bytes(x.len()));
        assert_eq!(q[0] & 15, 0b01_00, "-1 + 1 low, 0 + 1 next");
        assert_eq!(dequantize(DType::Ternary, &q, x.len()), x);
        assert_eq!(u16::from_ne_bytes([q[160], q[161]]), 0x3c00, "1 in f16");
        for h in 0..=u16::MAX {
            let v = f16_to_f32(h);
            assert!(v.is_nan() || to_f16(v) == h, "{h:#x}");
        }
    }

    /// The layout of the bytes: codes, then bf16 scales, with the codes of
    /// a q4 block j and j + 16 in the low and high bits of byte j.
    #[test]
    fn layout() {
        let mut x = vec![0f32; 32];
        x[0] = -8.0;
        x[1] = 1.0;
        x[17] = 7.0;
        let q = quantize(DType::Q4, &x);
        assert_eq!(q.len(), 18);
        assert_eq!(q[0], 0x80, "-8 + 8 low, 0 + 8 high");
        assert_eq!(q[1], 0xF9, "1 + 8 low, 7 + 8 high");
        assert_eq!(u16::from_ne_bytes([q[16], q[17]]), to_bf16(1.0));
        let q = quantize(DType::Q8, &x);
        assert_eq!(q.len(), 34);
        assert_eq!(q[0] as i8, -127);
        assert_eq!(q[17] as i8, 111, "7 * 127 / 8 rounded");
        assert_eq!(
            u16::from_ne_bytes([q[32], q[33]]),
            to_bf16(8.0 / 127.0),
            "the scale is the largest magnitude over 127, in bf16"
        );
        // fp4 has the places of q4 with codes of its own.
        x[1] = 1.5;
        x[17] = -12.0;
        let q = quantize(DType::Fp4, &x);
        assert_eq!(q.len(), 18);
        assert_eq!(q[0], 0x0E, "-8 low, 0 high");
        assert_eq!(q[1], 0xF2, "2 for the tie 1.5 low, -12 high");
        assert_eq!(u16::from_ne_bytes([q[16], q[17]]), to_bf16(1.0));
        assert_eq!(quantize(DType::Fp4, &[0.0; 32]), [0; 18]);
        assert_eq!(
            dequantize(DType::Q4, &quantize(DType::Q4, &[0.0; 32]), 32),
            [0.0; 32]
        );
    }
}
