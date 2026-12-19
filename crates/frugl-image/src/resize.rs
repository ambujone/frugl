//! Makes pictures smaller or larger, to the same pixels as the bicubic
//! filter of torchvision, which the processors of transformers use.
//!
//! The weights are computed as in `Resample.c` of Pillow, where torchvision has
//! them from. The license of Pillow is in `NOTICE.md`.

use crate::Rgb;

/// The pixels that make up one new pixel: the first and their weights.
struct Mix {
    first: usize,
    weights: Vec<i32>,
}

impl Rgb {
    /// The picture with another size.
    pub fn resized(self, width: usize, height: usize) -> Rgb {
        let mut p = self;
        if width != p.width {
            let (mixes, bits) = mixes(p.width, width);
            let mut data = Vec::with_capacity(width * p.height * 3);
            for row in p.data.chunks_exact(p.width * 3) {
                for mix in &mixes {
                    let mut sums = [0; 3];
                    let pixels = row[mix.first * 3..].as_chunks::<3>().0;
                    for (pixel, w) in pixels.iter().zip(&mix.weights) {
                        for (sum, &v) in sums.iter_mut().zip(pixel) {
                            *sum += i32::from(v) * w;
                        }
                    }
                    data.extend(sums.map(|s| round(s, bits)));
                }
            }
            p = Rgb { width, data, ..p };
        }
        if height != p.height {
            let n = width * 3;
            let mut data = Vec::with_capacity(n * height);
            let mut sums = vec![0; n];
            let (mixes, bits) = mixes(p.height, height);
            for mix in mixes {
                sums.fill(0);
                let rows = p.data[mix.first * n..].chunks_exact(n);
                for (row, w) in rows.zip(&mix.weights) {
                    for (sum, &v) in sums.iter_mut().zip(row) {
                        *sum += i32::from(v) * w;
                    }
                }
                data.extend(sums.iter().map(|&s| round(s, bits)));
            }
            p = Rgb { height, data, ..p };
        }
        p
    }
}

fn round(sum: i32, bits: u32) -> u8 {
    ((sum + (1 << (bits - 1))) >> bits).clamp(0, 255) as u8
}

/// What each of `to` pixels is made of when there were `from`, and how many
/// bits the weights have after the point.
fn mixes(from: usize, to: usize) -> (Vec<Mix>, u32) {
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    let parts: Vec<(usize, Vec<f64>)> = (0..to)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale;
            let first = (centre - 2.0 * wide + 0.5).max(0.0) as usize;
            let end = ((centre + 2.0 * wide + 0.5) as usize).min(from);
            let mut weights: Vec<f64> = (first..end)
                .map(|x| cubic((x as f64 - centre + 0.5) / wide))
                .collect();
            let sum: f64 = weights.iter().sum();
            weights.iter_mut().for_each(|w| *w /= sum);
            (first, weights)
        })
        .collect();
    // As many bits as leave the largest weight below 2^15.
    let largest = parts.iter().flat_map(|p| &p.1).copied().fold(0.0, f64::max);
    let fixed = |w: f64, bits: u32| (w * f64::from(1 << bits)).round() as i32;
    let fits = |bits: &u32| fixed(largest, *bits) < 1 << 15;
    let bits = (1..=22).take_while(fits).last().unwrap_or(1);
    let mix = |(first, weights): (usize, Vec<f64>)| Mix {
        first,
        weights: weights.iter().map(|&w| fixed(w, bits)).collect(),
    };
    (parts.into_iter().map(mix).collect(), bits)
}

/// The weight of a pixel that is `x` new pixels away.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}
