//! The values in the blocks of ggml that frugl reads and does not write: those
//! of the files that llama.cpp makes with names such as Q4_K_M.
//!
//! The layouts are those of `ggml-quants.c` in llama.cpp and for PQ2_0 and PTQ1_0 in
//! <https://github.com/PrismML-Eng/llama.cpp>, which both have the MIT license. The code is
//! frugl's own.

use super::{Stored, iq};
use crate::safetensors::f16_to_f32;
use frugl_ir::QBLOCK;

/// The values of a large block. It has smaller ones, whose scales are stored in
/// 4 or 6 bits and share the f16 scale of the block.
pub(super) const LARGE: usize = 256;

/// The values that the codes of the IQ4 blocks stand for.
const IQ4: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// The values in the blocks `b` of `kind`.
pub(super) fn values(kind: Stored, b: &[u8]) -> Vec<f32> {
    let size = kind.bytes(kind.block());
    let mut out = Vec::with_capacity(b.len() / size * kind.block());
    let one = match kind {
        Stored::Q4_1 | Stored::Q5_1 => with_lowest,
        Stored::Mxfp4 => mxfp4,
        Stored::Q1_0 => q1_0,
        Stored::Q2_0 | Stored::Pq2_0 => q2_0,
        Stored::Ptq1_0 => ptq1_0,
        Stored::Q2K => q2_k,
        Stored::Q3K => q3_k,
        Stored::Q4K | Stored::Q5K => q4_k,
        Stored::Q6K => q6_k,
        Stored::Iq4Nl => iq4_nl,
        Stored::Iq4Xs => iq4_xs,
        _ => {
            b.chunks_exact(size)
                .for_each(|b| iq::values(kind, b, &mut out));
            return out;
        }
    };
    b.chunks_exact(size).for_each(|b| one(b, &mut out));
    out
}

/// The f16 value at byte `at` of `b`.
pub(super) fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// The 4 bits of value `i`, where each `n` bytes hold `2 * n` values: first the
/// low halves of all of them and then the high ones.
fn nibble(b: &[u8], i: usize, n: usize) -> u8 {
    b[i / (2 * n) * n + i % n] >> (i / n % 2 * 4) & 15
}

/// The 2 bits of value `i`, where each 32 bytes hold 128 values.
fn quarter(b: &[u8], i: usize) -> u8 {
    b[i / 128 * 32 + i % 32] >> (i / 32 % 4 * 2) & 3
}

/// Q4_1 and Q5_1: a scale, the lowest value, for Q5_1 the fifth bits, the codes.
fn with_lowest(b: &[u8], out: &mut Vec<f32>) {
    let (head, codes) = b.split_at(b.len() - QBLOCK / 2);
    let (scale, lowest) = (half(head, 0), half(head, 2));
    out.extend((0..QBLOCK).map(|i| {
        let fifth = head.get(4 + i / 8).map_or(0, |bits| bits >> (i % 8) & 1);
        f32::from(nibble(codes, i, 16) | fifth << 4) * scale + lowest
    }));
}

/// Q2_K: for each 16 values 4 bits of scale and 4 of offset, 2 bits a value, the
/// scale of the scales and that of the offsets.
fn q2_k(b: &[u8], out: &mut Vec<f32>) {
    let (scale, offset) = (half(b, 80), half(b, 82));
    out.extend((0..LARGE).map(|i| {
        let s = b[i / 16];
        scale * f32::from(s & 15) * f32::from(quarter(&b[16..], i)) - offset * f32::from(s >> 4)
    }));
}

/// Q3_K: the third bits, 2 bits a value, for each 16 values 6 bits of scale and the
/// scale of those.
fn q3_k(b: &[u8], out: &mut Vec<f32>) {
    let (scales, scale) = (&b[96..108], half(b, 108));
    out.extend((0..LARGE).map(|i| {
        let j = i / 16;
        let low = scales[j % 8] >> (j / 8 * 4) & 15;
        let high = scales[8 + j % 4] >> (j / 4 * 2) & 3;
        let code = quarter(&b[32..], i) | (b[i % 32] >> (i / 32) & 1) << 2;
        scale * (f32::from(low | high << 4) - 32.0) * (f32::from(code) - 4.0)
    }));
}

/// MXFP4: the power of two, whose exponent is a byte with 127 for 0, and the codes, of
/// which byte `j` has those of value `j` and, in its high half, of value `j + 16`. A
/// code is a sign and what it stands for.
fn mxfp4(b: &[u8], out: &mut Vec<f32>) {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let scale = 2f32.powi(i32::from(b[0]) - 127);
    let value = |c: u8| VALUES[usize::from(c & 7)] * if c & 8 == 0 { scale } else { -scale };
    out.extend((0..QBLOCK).map(|i| value(b[1 + i % 16] >> (i / 16 * 4))));
}

/// Q1_0: a scale and a bit for each value, 1 for a plus.
fn q1_0(b: &[u8], out: &mut Vec<f32>) {
    let scale = half(b, 0);
    let bit = |i: usize| b[2 + i / 8] >> (i % 8) & 1;
    out.extend((0..128).map(|i| if bit(i) == 1 { scale } else { -scale }));
}

/// Q2_0 and PQ2_0: a scale and the codes from -1 to 2.
fn q2_0(b: &[u8], out: &mut Vec<f32>) {
    let scale = half(b, 0);
    let code = |i: usize| b[2 + i / 4] >> (i % 4 * 2) & 3;
    out.extend((0..4 * (b.len() - 2)).map(|i| scale * (f32::from(code(i)) - 1.0)));
}

/// PTQ1_0: the codes from -1 to 1 and a scale. A byte holds 5 digits to the base 3,
/// or 4 in the last two bytes, as a fraction of 256. The bytes are in runs of 16, 8 and
/// 2, each with the first digit of all its bytes before the second of all.
fn ptq1_0(b: &[u8], out: &mut Vec<f32>) {
    let scale = half(b, 26);
    for (run, digits) in [(0..16, 5), (16..24, 5), (24..26, 4)] {
        let mut rest = [0u8; 16];
        let rest = &mut rest[..run.len()];
        rest.copy_from_slice(&b[run]);
        for _ in 0..digits {
            for r in rest.iter_mut() {
                let three = u16::from(*r) * 3;
                out.push(scale * (f32::from(three >> 8) - 1.0));
                *r = three as u8;
            }
        }
    }
}

/// Q4_K and Q5_K: the scale of the scales, that of the offsets, for each 32 values
/// 6 bits of scale and 6 of offset, for Q5_K the fifth bits, the codes.
fn q4_k(b: &[u8], out: &mut Vec<f32>) {
    let (scale, offset, s) = (half(b, 0), half(b, 2), &b[4..16]);
    let (fifth, codes) = b[16..].split_at(b.len() - 16 - 128);
    out.extend((0..LARGE).map(|i| {
        let j = i / 32;
        // The upper four have their high bits in those of the lower four.
        let six = |at: usize, shift: u8| match j < 4 {
            true => s[at + j] & 63,
            false => s[4 + j] >> shift & 15 | s[at + j - 4] >> 6 << 4,
        };
        let bit = fifth.get(i % 32).map_or(0, |bits| bits >> j & 1);
        let code = f32::from(nibble(codes, i, 32) | bit << 4);
        scale * f32::from(six(0, 0)) * code - offset * f32::from(six(4, 4))
    }));
}

/// Q6_K: 4 bits a value, the other 2 bits, for each 16 values 8 bits of scale and the
/// scale of those.
fn q6_k(b: &[u8], out: &mut Vec<f32>) {
    let (scales, scale) = (&b[192..208], half(b, 208));
    out.extend((0..LARGE).map(|i| {
        // The low halves of 64 bytes and then the high ones.
        let code = nibble(b, i, 64) | quarter(&b[128..], i) << 4;
        scale * f32::from(scales[i / 16] as i8) * (f32::from(code) - 32.0)
    }));
}

/// IQ4_NL: a scale and the codes of [`IQ4`].
fn iq4_nl(b: &[u8], out: &mut Vec<f32>) {
    let scale = half(b, 0);
    out.extend((0..QBLOCK).map(|i| scale * IQ4[usize::from(nibble(&b[2..], i, 16))]));
}

/// IQ4_XS: the scale of the scales, for each 32 values 6 bits of scale and the codes
/// of [`IQ4`].
fn iq4_xs(b: &[u8], out: &mut Vec<f32>) {
    let (scale, high) = (half(b, 0), u16::from_le_bytes([b[2], b[3]]));
    out.extend((0..LARGE).map(|i| {
        let j = i / 32;
        let s = b[4 + j / 2] >> (j % 2 * 4) & 15 | ((high >> (2 * j) & 3) as u8) << 4;
        scale * (f32::from(s) - 32.0) * IQ4[usize::from(nibble(&b[8..], i, 16))]
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sums of `i * x[i]` for `i` from 1, where `x` is what `gguf-py` 0.19 of llama.cpp
    /// reads in the same blocks.
    #[test]
    fn reads_blocks_as_llama_cpp() {
        let cases: [(Stored, &[usize], f64); 19] = [
            (Stored::Q4_1, &[0, 2], 1340.5),
            (Stored::Q5_1, &[0, 2], 2597.25),
            (Stored::Q2K, &[80, 82], -16933.25),
            (Stored::Q3K, &[108], -7432.25),
            (Stored::Q4K, &[0, 2], 1459899.75),
            (Stored::Q5K, &[0, 2], 3821410.0),
            (Stored::Q6K, &[208], -307497.5),
            (Stored::Iq4Nl, &[0], 1259.0),
            (Stored::Iq4Xs, &[0], 1088955.0),
            // These are from `ggml-quants.c`.
            (Stored::Mxfp4, &[], 7.036_639_274_571_425e-28),
            (Stored::Q1_0, &[0], 227.0),
            (Stored::Q2_0, &[0], 336.5),
            (Stored::Iq1S, &[0], 3815.0),
            (Stored::Iq1M, &[], 801.103_210_449_218_8),
            (Stored::Iq2Xxs, &[0], -24417.65625),
            (Stored::Iq2Xs, &[0], -86865.09375),
            (Stored::Iq2S, &[0], -20470.375),
            (Stored::Iq3Xxs, &[0], 113130.25),
            (Stored::Iq3S, &[0], 252259.5),
        ];
        for (kind, halves, want) in cases {
            let mut b: Vec<u8> = (0..kind.bytes(kind.block()))
                .map(|i| ((i * 73 + i * i * 11 + 29) % 251) as u8)
                .collect();
            // 0.25 and 0.5 as f16, in place of what may be no number.
            for (&at, half) in halves.iter().zip([0x3400u16, 0x3800]) {
                b[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
            let x = values(kind, &b);
            assert_eq!(x.len(), kind.block(), "{kind:?}");
            let sum = (1..).zip(&x).map(|(i, &x)| f64::from(i) * f64::from(x));
            assert_eq!(sum.sum::<f64>(), want, "{kind:?}");
        }
    }
}
