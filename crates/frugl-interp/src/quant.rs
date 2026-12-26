//! Weights quantized in blocks, as `DType::Q8` and `DType::Q4` store them.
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
//! The C runtime's `frugl_q_store` computes the same bits, for params
//! that a model initializes itself.

use crate::float::to_bf16;
use frugl_ir::{DType, QBLOCK};

/// The bytes of a tensor of `dtype`, q8 or q4, that holds `x`, as the
/// arena keeps it: the codes, then the scales. `x.len()` is a multiple of
/// [`QBLOCK`].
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
    assert!(x.len().is_multiple_of(QBLOCK), "{dtype} needs whole blocks");
    let per = (dtype.code_bytes(QBLOCK)) as usize;
    let blocks = x.chunks(QBLOCK).zip(codes.chunks_mut(per));
    for ((b, c), s) in blocks.zip(scales.chunks_mut(2)) {
        let (scale, q) = block(dtype, b);
        s.copy_from_slice(&scale.to_ne_bytes());
        match dtype {
            DType::Q8 => {
                for (c, q) in c.iter_mut().zip(q) {
                    *c = q as u8;
                }
            }
            _ => {
                let half = QBLOCK / 2;
                for (j, c) in c.iter_mut().enumerate() {
                    *c = ((q[j] + 8) as u8) | (((q[j + half] + 8) as u8) << 4);
                }
            }
        }
    }
}

/// The bf16 scale and the codes of one block.
fn block(dtype: DType, b: &[f32]) -> (u16, [i8; QBLOCK]) {
    let (top, lo, hi) = match dtype {
        // The value of largest magnitude, the first of them on a tie.
        DType::Q8 => (
            b.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0,
            -127.0,
            127.0,
        ),
        DType::Q4 => {
            let m = b
                .iter()
                .fold(0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
            (m / -8.0, -8.0, 7.0)
        }
        d => panic!("{d} is not quantized"),
    };
    let bits = match to_bf16(top) {
        // -0 and +0 both store zeros.
        0x8000 => 0,
        h => h,
    };
    let s = bf16(bits);
    let mut q = [0i8; QBLOCK];
    if s != 0.0 {
        for (q, &x) in q.iter_mut().zip(b) {
            *q = (x / s).round().clamp(lo, hi) as i8;
        }
    }
    (bits, q)
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The values that `bytes`, a tensor of `elems` values of `dtype` as
/// [`quantize`] makes it, holds: each code times its block's scale, in
/// f32.
pub fn dequantize(dtype: DType, bytes: &[u8], elems: usize) -> Vec<f32> {
    let (codes, scales) = bytes.split_at(dtype.code_bytes(elems) as usize);
    let per = dtype.code_bytes(QBLOCK) as usize;
    let mut out = Vec::with_capacity(elems);
    for (c, s) in codes.chunks(per).zip(scales.chunks(2)) {
        let s = bf16(u16::from_ne_bytes([s[0], s[1]]));
        match dtype {
            DType::Q8 => out.extend(c.iter().map(|&c| c as i8 as f32 * s)),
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

    /// Quantizing again gives the same bytes, so values that went through
    /// a quantized tensor keep their bits.
    #[test]
    fn quantizing_held_values_keeps_them() {
        for dtype in [DType::Q8, DType::Q4] {
            let q = quantize(dtype, &values());
            let y = dequantize(dtype, &q, 64);
            assert_eq!(quantize(dtype, &y), q, "{dtype}");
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
        assert_eq!(
            dequantize(DType::Q4, &quantize(DType::Q4, &[0.0; 32]), 32),
            [0.0; 32]
        );
    }
}
