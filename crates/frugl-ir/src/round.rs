//! Rounding a value to one that a dtype holds.

use crate::DType;

impl DType {
    /// `x` rounded to a value of this dtype by the IR's conversion rules:
    /// round to nearest even for floats, truncate toward zero and saturate
    /// for integers (NaN becomes 0), and `x != 0` for bool. Panics for a
    /// quantized dtype, which rounds whole blocks.
    pub fn round(self, x: f64) -> f64 {
        match self {
            DType::F32 => x as f32 as f64,
            DType::BF16 => f32::from_bits(bf16_bits(to_f32_odd(x)) << 16) as f64,
            DType::F16 => f16_round(to_f32_odd(x)) as f64,
            DType::I32 => (x as i32) as f64,
            DType::I8 => (x as i8) as f64,
            DType::Bool => (x != 0.0) as u8 as f64,
            DType::Q8 | DType::Q4 | DType::Ternary | DType::Fp4 => {
                panic!("{self} rounds values by blocks")
            }
        }
    }
}

/// `x` as f32, where a value between two of f32 becomes the one with an odd
/// last bit. Rounding that to a shorter format gives what rounding `x` once
/// does, while the nearest f32 can be the middle of two shorter values.
fn to_f32_odd(x: f64) -> f32 {
    let y = x as f32;
    if y as f64 == x || !y.is_finite() || y.to_bits() & 1 == 1 {
        return y;
    }
    // The neighbor of `y` on the side of `x` is odd.
    let bits = y.to_bits();
    f32::from_bits(match (y as f64).abs() < x.abs() {
        true => bits + 1,
        false => bits - 1,
    })
}

/// Upper 16 bits of `x` rounded to nearest even, as bf16 bits.
pub fn bf16_bits(x: f32) -> u32 {
    let b = x.to_bits();
    if x.is_nan() {
        return (b >> 16) | 0x40;
    }
    (b + 0x7FFF + ((b >> 16) & 1)) >> 16
}

/// `x` rounded to the nearest IEEE binary16 value (ties to even), returned
/// as f32. Values beyond the f16 range become infinity.
pub fn f16_round(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = x.abs();
    // f16 has 10 fraction bits. Below 2^-14 the spacing is fixed at 2^-24.
    let exp = (((a.to_bits() >> 23) & 0xFF) as i32 - 127).max(-14);
    let ulp = 2f32.powi(exp - 10);
    let r = (a / ulp).round_ties_even() * ulp;
    let r = if r >= 65520.0 { f32::INFINITY } else { r };
    r.copysign(x)
}
