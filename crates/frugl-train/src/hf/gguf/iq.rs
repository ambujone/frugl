//! The values in the blocks of ggml with 1 to 3 bits a value: IQ1, IQ2 and IQ3.
//!
//! A number picks 8 values, or 4 in IQ3, out of a list that llama.cpp has. `iq.bin`
//! holds those lists as llama.cpp makes them from, one number of 16 bits for each
//! group of values. They are data of `ggml-quants.c` in llama.cpp, Copyright (c)
//! 2023-2026 The ggml authors, under the MIT license in `NOTICE.md`.
//! `scripts/iq-grids.py` takes them from there. The code is frugl's own.

use super::Stored;
use super::blocks::{LARGE, half};
use frugl_ir::QBLOCK;

/// The lists: 256 numbers for IQ2_XXS, 512 for IQ2_XS, 1024 for IQ2_S, 2048 for IQ1,
/// 256 for IQ3_XXS and 512 for IQ3_S.
static LISTS: &[u8] = include_bytes!("iq.bin");

// Where each list starts.
const XXS2: usize = 0;
const XS2: usize = 256;
const S2: usize = 768;
const ONE: usize = 1792;
const XXS3: usize = 3840;
const S3: usize = 4096;

/// Entry `i` of the list that starts at `list`.
fn entry(list: usize, i: usize) -> u16 {
    let at = 2 * (list + i);
    u16::from_le_bytes([LISTS[at], LISTS[at + 1]])
}

fn two(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn four(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// The signs of 8 values from 7 bits: the last makes the number of minuses even.
fn signs(seven: u32) -> u8 {
    let s = (seven & 127) as u8;
    s | ((s.count_ones() & 1) as u8) << 7
}

/// -1 if value `j` of 8 has a minus, or else 1.
fn sign(signs: u8, j: usize) -> f32 {
    if signs >> j & 1 == 1 { -1.0 } else { 1.0 }
}

/// 8 values of IQ2 out of `list`.
fn eight2(list: usize, i: usize, scale: f32, signs: u8, out: &mut Vec<f32>) {
    let e = entry(list, i);
    out.extend((0..8).map(|j| {
        let x = [8.0, 25.0, 43.0, 0.0][usize::from(e >> (2 * j) & 3)];
        scale * x * sign(signs, j)
    }));
}

/// 8 values of IQ3 as two groups out of `list`, whose codes stand for `levels`.
fn eight3(list: usize, i: [usize; 2], levels: [u8; 8], scale: f32, signs: u8, out: &mut Vec<f32>) {
    let e = i.map(|i| entry(list, i));
    out.extend((0..8).map(|j| {
        let c = e[j / 4] >> (3 * (j % 4)) & 7;
        scale * f32::from(levels[usize::from(c)]) * sign(signs, j)
    }));
}

/// 8 values of IQ1, whose codes are -1, 0 and 1. `up` says to which side all of them
/// are moved.
fn eight1(i: usize, scale: f32, up: bool, out: &mut Vec<f32>) {
    let (e, more) = (entry(ONE, i), if up { 0.125 } else { -0.125 });
    out.extend((0..8).map(|j| scale * (f32::from(e >> (2 * j) & 3) - 1.0 + more)));
}

/// The values in the block `b` of `kind`.
pub(super) fn values(kind: Stored, b: &[u8], out: &mut Vec<f32>) {
    let nibble = |x: u8, high: bool| f32::from(if high { x >> 4 } else { x & 15 });
    // IQ1_M has its scale in what the 3 bits of the others leave of 4 numbers.
    let d = match kind {
        Stored::Iq1M => {
            let s: [u8; 4] = std::array::from_fn(|i| b[48 + 2 * i + 1] >> 4);
            half(&[s[0] | s[1] << 4, s[2] | s[3] << 4], 0)
        }
        _ => half(b, 0),
    };
    // Each 32 values, and in them each 8.
    for (k, l) in (0..LARGE / QBLOCK).flat_map(|k| (0..4).map(move |l| (k, l))) {
        let at = 4 * k + l;
        match kind {
            Stored::Iq2Xxs => {
                let more = four(b, 2 + 8 * k + 4);
                let scale = d * (0.5 + (more >> 28) as f32) * 0.25;
                let i = usize::from(b[2 + 8 * k + l]);
                eight2(XXS2, i, scale, signs(more >> (7 * l)), out);
            }
            Stored::Iq2Xs => {
                let (x, scales) = (two(b, 2 + 2 * at), b[66 + k]);
                let scale = d * (0.5 + nibble(scales, l > 1)) * 0.25;
                eight2(XS2, x & 511, scale, signs(x as u32 >> 9), out);
            }
            Stored::Iq2S => {
                let high = usize::from(b[66 + k] >> (2 * l) & 3) << 8;
                let scale = d * (0.5 + nibble(b[74 + k], l > 1)) * 0.25;
                eight2(S2, usize::from(b[2 + at]) | high, scale, b[34 + at], out);
            }
            Stored::Iq3Xxs => {
                let more = four(b, 66 + 4 * k);
                let scale = d * (0.5 + (more >> 28) as f32) * 0.5;
                let i = [0, 1].map(|n| usize::from(b[2 + 2 * at + n]));
                eight3(
                    XXS3,
                    i,
                    [4, 12, 20, 28, 36, 44, 52, 62],
                    scale,
                    signs(more >> (7 * l)),
                    out,
                );
            }
            Stored::Iq3S => {
                let i = [0, 1].map(|n| {
                    let high = b[66 + k] >> (2 * l + n) & 1;
                    usize::from(b[2 + 2 * at + n]) | usize::from(high) << 8
                });
                let scale = d * (1.0 + 2.0 * nibble(b[106 + k / 2], k % 2 == 1));
                eight3(S3, i, [1, 3, 5, 7, 9, 11, 13, 15], scale, b[74 + at], out);
            }
            Stored::Iq1S => {
                let more = two(b, 34 + 2 * k);
                let scale = d * (2 * (more >> 12 & 7) + 1) as f32;
                let i = usize::from(b[2 + at]) | (more >> (3 * l) & 7) << 8;
                eight1(i, scale, more >> 15 == 0, out);
            }
            Stored::Iq1M => {
                let more = usize::from(b[32 + at / 2] >> (l % 2 * 4) & 15);
                let scales = two(b, 48 + k / 2 * 2) >> (6 * (k % 2) + l / 2 * 3);
                let scale = d * (2 * (scales & 7) + 1) as f32;
                let i = usize::from(b[at]) | (more & 7) << 8;
                eight1(i, scale, more >> 3 == 0, out);
            }
            _ => unreachable!("`blocks::values` reads it"),
        }
    }
}
