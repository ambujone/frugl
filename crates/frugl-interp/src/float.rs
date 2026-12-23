use frugl_ir::DType;
use std::fmt::{Debug, Display};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The interpreter's arithmetic type: f32 or f64.
pub trait Float:
    Copy
    + PartialOrd
    + Debug
    + Display
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const INFINITY: Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn tanh(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn abs(self) -> Self;
    fn powf(self, e: Self) -> Self;
    /// The IR's max: a NaN operand gives the other one and -0 is below
    /// +0, whatever the order of the operands.
    fn max(self, o: Self) -> Self;
    /// The IR's min, with the rules of `max`.
    fn min(self, o: Self) -> Self;
}

macro_rules! impl_float {
    ($t:ty, $tanh:expr) => {
        impl Float for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const INFINITY: Self = <$t>::INFINITY;
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
            fn ln(self) -> Self {
                <$t>::ln(self)
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn tanh(self) -> Self {
                $tanh(self)
            }
            fn sin(self) -> Self {
                <$t>::sin(self)
            }
            fn cos(self) -> Self {
                <$t>::cos(self)
            }
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            fn powf(self, e: Self) -> Self {
                <$t>::powf(self, e)
            }
            fn max(self, o: Self) -> Self {
                match self == o {
                    true if self.is_sign_negative() => o,
                    true => self,
                    false => <$t>::max(self, o),
                }
            }
            fn min(self, o: Self) -> Self {
                match self == o {
                    true if self.is_sign_negative() => self,
                    true => o,
                    false => <$t>::min(self, o),
                }
            }
        }
    };
}

impl_float!(f32, tanh_f32);
impl_float!(f64, f64::tanh);

/// The IR's tanh in f32, with the bits of `frugl_tanhf` in the C runtime,
/// which explains the method. It is made of f32 multiplies, adds and one
/// divide, so its bits are the same on every machine. It is odd and
/// monotonic and at most 1.4 ulp from tanh.
pub fn tanh_f32(x: f32) -> f32 {
    let sign = x.to_bits() & 0x8000_0000;
    let a = f32::from_bits(x.to_bits() & 0x7FFF_FFFF);
    // Also turns a NaN into 10, so that k is always a small integer.
    let c = if a < 10.0 { a } else { 10.0 };
    let z = c * c;
    let q = -0.3333333
        + z * (0.1333325
            + z * (-0.05394772 + z * (0.021682266 + z * (-0.008081051 + z * 0.002015633))));
    let low = c + c * (z * q);
    let t = c + c;
    // Adding and subtracting 1.5 * 2^23 rounds to the nearest integer.
    let k = (t * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0;
    let r = (t - k * 0.6933594) + k * 0.00021219444;
    let p = 0.5
        + r * (0.16666667
            + r * (0.041666467 + r * (0.008333286 + r * (0.001393365 + r * 0.00019907583))));
    let e = (1.0 + (r + r * r * p)) * f32::from_bits(((k as i32 + 127) as u32) << 23);
    let high = 1.0 - 2.0 / (e + 1.0);
    let y = f32::from_bits((if c < 0.625 { low } else { high }).to_bits() | sign);
    if x.is_nan() { x } else { y }
}

/// Rounds `v` to a value representable in `dtype`, using the IR's conversion
/// rules: round to nearest even for floats, truncate toward zero and saturate
/// for integers (NaN becomes 0), and `v != 0` for bool. A quantized dtype
/// rounds whole blocks: see [`crate::round_values`].
pub fn round_to<F: Float>(dtype: DType, v: F) -> F {
    let x = v.to_f64();
    let r = match dtype {
        DType::F32 => return v,
        DType::BF16 => f32::from_bits(bf16_bits(to_f32_odd(x)) << 16) as f64,
        DType::F16 => f16_round(to_f32_odd(x)) as f64,
        DType::I32 => (x as i32) as f64,
        DType::I8 => (x as i8) as f64,
        DType::Bool => (x != 0.0) as u8 as f64,
        DType::Q8 | DType::Q4 => panic!("{dtype} rounds values by blocks"),
    };
    F::from_f64(r)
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

/// The bits of `x` rounded to bf16, to nearest even. A NaN stays a NaN,
/// made quiet.
pub fn to_bf16(x: f32) -> u16 {
    bf16_bits(x) as u16
}

/// The bits of `x` rounded to f16, to nearest even. Values beyond the f16
/// range become infinity and a NaN stays a NaN, made quiet.
pub fn to_f16(x: f32) -> u16 {
    let r = f16_round(x);
    let sign = (r.is_sign_negative() as u16) << 15;
    let a = r.abs();
    if a.is_nan() {
        return sign | 0x7E00;
    }
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    // Below 2^-14 an f16 is a whole number of 2^-24, which `r` holds.
    if a < 2f32.powi(-14) {
        return sign | (a * 2f32.powi(24)) as u16;
    }
    let b = a.to_bits();
    let exp = (b >> 23) as u16 + 15 - 127;
    sign | (exp << 10) | ((b >> 13) & 0x3FF) as u16
}

/// Upper 16 bits of `x` rounded to nearest even, as bf16 bits.
fn bf16_bits(x: f32) -> u32 {
    let b = x.to_bits();
    if x.is_nan() {
        return (b >> 16) | 0x40;
    }
    (b + 0x7FFF + ((b >> 16) & 1)) >> 16
}

/// `x` rounded to the nearest IEEE binary16 value (ties to even), returned
/// as f32. Values beyond the f16 range become infinity.
fn f16_round(x: f32) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The f32 tanh against the f64 one: at most 1.4 ulp away, odd,
    /// monotonic and exact at the ends.
    #[test]
    fn tanh_f32_is_close_odd_and_monotonic() {
        let ulps = |x: f32| {
            let (got, want) = (tanh_f32(x), (x as f64).tanh());
            let ulp =
                (f32::from_bits((want as f32).abs().to_bits() + 1) - (want as f32).abs()) as f64;
            (got as f64 - want).abs() / ulp
        };
        // Every 4099th f32 from the smallest to 16.
        let mut prev = 0.0f32;
        for bits in (1..16.0f32.to_bits()).step_by(4099) {
            let x = f32::from_bits(bits);
            let y = tanh_f32(x);
            assert!(ulps(x) <= 1.4, "tanh({x}) = {y}, {} ulp", ulps(x));
            assert!(y >= prev && y <= 1.0, "tanh({x}) = {y} after {prev}");
            assert_eq!(tanh_f32(-x).to_bits(), (-y).to_bits(), "tanh(-{x})");
            prev = y;
        }
        assert_eq!(tanh_f32(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(tanh_f32(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(tanh_f32(1e-30), 1e-30);
        assert_eq!(tanh_f32(f32::INFINITY), 1.0);
        assert_eq!(tanh_f32(f32::NEG_INFINITY), -1.0);
        assert_eq!(tanh_f32(1e30), 1.0);
        assert!(tanh_f32(f32::NAN).is_nan());
    }

    #[test]
    fn rounding() {
        assert_eq!(round_to(DType::BF16, 1.0f64 + 1.0 / 256.0), 1.0);
        assert_eq!(
            round_to(DType::BF16, 1.0f64 + 3.0 / 256.0),
            1.0 + 4.0 / 256.0
        );
        assert_eq!(round_to(DType::F16, 1.0f64 + 1.0 / 4096.0), 1.0);
        assert_eq!(round_to(DType::F16, 65519.0f64), 65504.0);
        assert_eq!(round_to(DType::F16, 65520.0f64), f64::INFINITY);
        assert_eq!(
            round_to(DType::F16, 3.0f64 * 2f64.powi(-25)),
            2f64.powi(-23)
        );
        assert_eq!(round_to(DType::I32, -2.7f64), -2.0);
        assert_eq!(round_to(DType::I8, 300.0f64), 127.0);
        assert_eq!(round_to(DType::I32, f64::NAN), 0.0);
        assert_eq!(round_to(DType::Bool, -0.5f64), 1.0);
    }

    /// A value next to the middle of two rounds to the nearer one, also when
    /// f32 only holds the middle.
    #[test]
    fn f64_rounds_once() {
        for (dtype, half) in [(DType::F16, 2f64.powi(-11)), (DType::BF16, 2f64.powi(-8))] {
            let (even, odd) = (1.0, 1.0 + 2.0 * half);
            let (middle, bit) = (1.0 + half, 2f64.powi(-40));
            for sign in [1.0, -1.0] {
                let r = |x: f64| sign * round_to(dtype, sign * x);
                assert_eq!(
                    [r(middle - bit), r(middle), r(middle + bit)],
                    [even, even, odd]
                );
                let (next, end) = (middle + 2.0 * half, 1.0 + 4.0 * half);
                assert_eq!([r(next - bit), r(next), r(next + bit)], [odd, end, end]);
            }
        }
        // Half of the smallest f16 is the middle of 0 and that.
        let tiny = 2f64.powi(-25);
        assert_eq!(round_to(DType::F16, tiny), 0.0);
        assert_eq!(round_to(DType::F16, tiny * (1.0 + 1e-12)), 2.0 * tiny);
        assert_eq!(round_to(DType::F16, 1e-300), 0.0);
        assert_eq!(round_to(DType::BF16, 1e300), f64::INFINITY);
    }

    #[test]
    fn f16_bits() {
        let cases = [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (1.0 + 1.0 / 4096.0, 0x3C00),
            (65504.0, 0x7BFF),
            (65520.0, 0x7C00),
            (f32::NEG_INFINITY, 0xFC00),
            (2f32.powi(-14), 0x0400),
            (2f32.powi(-24), 0x0001),
            (3.0 * 2f32.powi(-25), 0x0002),
        ];
        for (x, bits) in cases {
            assert_eq!(to_f16(x), bits, "{x}");
        }
        assert_eq!(to_f16(f32::NAN) & 0x7E00, 0x7E00);
    }
}
