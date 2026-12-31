use crate::Tensor;
use frugl_ir::{DType, Op, TINY, TensorType, bf16_bits, math};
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
    /// The IR's pow, with the cases of `frugl_powf` in `frugl_rt.h`.
    fn powf(self, e: Self) -> Self;
    /// The IR's max: a NaN operand gives the other one and -0 is below
    /// +0, whatever the order of the operands.
    fn max(self, o: Self) -> Self;
    /// The IR's min, with the rules of `max`.
    fn min(self, o: Self) -> Self;
    /// The number, or 0 where it is closer to 0 than [`TINY`].
    fn no_tiny(self) -> Self {
        match self.abs() < Self::from_f64(TINY as f64) {
            true => Self::ZERO,
            false => self,
        }
    }
    /// The sum in order in f64, rounded once.
    fn wide_sum(terms: impl Iterator<Item = Self>) -> Self {
        Self::from_f64(terms.fold(0.0, |s, v| s + v.to_f64()))
    }
    /// As [`crate::eval_op`]. These two compile here for each type, and not
    /// again in every program that runs the interpreter.
    fn eval_op(op: &Op, a: &[&Tensor<Self>], ty: &TensorType) -> Result<Tensor<Self>, String>;
    /// As [`crate::round_values`].
    fn round_values(dtype: DType, x: Vec<Self>) -> Vec<Self>;
}

macro_rules! impl_float {
    ($t:ty, $exp:expr, $ln:expr, $tanh:expr, $sin:expr, $cos:expr, $pow:expr) => {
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
            #[inline]
            fn exp(self) -> Self {
                $exp(self)
            }
            fn ln(self) -> Self {
                $ln(self)
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn tanh(self) -> Self {
                $tanh(self)
            }
            fn sin(self) -> Self {
                $sin(self)
            }
            fn cos(self) -> Self {
                $cos(self)
            }
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            #[inline]
            fn powf(self, e: Self) -> Self {
                match e {
                    2.0 => self * self,
                    1.0 => self,
                    -1.0 => 1.0 / self,
                    _ => $pow(self, e),
                }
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
            fn eval_op(op: &Op, a: &[&Tensor<$t>], ty: &TensorType) -> Result<Tensor<$t>, String> {
                crate::ops::compute(op, a, ty)
            }
            fn round_values(dtype: DType, x: Vec<$t>) -> Vec<$t> {
                crate::quant::rounded(dtype, x)
            }
        }
    };
}

/// A function of f64 as one of f32: it rounds once.
macro_rules! narrow {
    ($f:path) => {
        |x: f32| $f(f64::from(x)) as f32
    };
}

impl_float!(
    f32,
    exp_f32,
    narrow!(math::log),
    tanh_f32,
    narrow!(math::sin),
    narrow!(math::cos),
    math::powf
);
impl_float!(
    f64,
    math::exp,
    math::ln,
    math::tanh,
    math::sin,
    math::cos,
    math::pow
);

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

/// `exp(x)` in f32 with the operations of `frugl_expf` in `frugl_rt.h` in
/// the same order, so that the compiled step gives the same bits. Every
/// result is within 1.03 ulp of the true value. `frugl_rt.h` says how it
/// works.
#[inline]
pub fn exp_f32(x: f32) -> f32 {
    // As written in C: from -104 down the result is 0 without a product that
    // underflows, which is slow. A NaN compares false too.
    let z = if x > -104.0 { x } else { 0.0 };
    let z = if z < 89.0 { z } else { 89.0 };
    // The f32 nearest to 1 / ln 2, which C writes as 1.442695f.
    let t = z * std::f32::consts::LOG2_E;
    let k = (t + 256.5) as i32 - 256;
    let kf = k as f32;
    let r = z - kf * 0.69314575;
    let r = r - kf * 1.4286068e-6;
    let mut q = 0.0001984127_f32;
    for c in [0.0013888889, 0.008333334, 0.041666668, 0.16666667, 0.5] {
        q = q * r + c;
    }
    let q = 1.0 + (r + r * r * q);
    let pow2 = |k: i32| f32::from_bits(((k + 127) as u32) << 23);
    let q = q * pow2(k / 2) * pow2(k - k / 2);
    let q = if x > -104.0 { q } else { 0.0 };
    q + if x.is_nan() { x } else { 0.0 }
}

/// Rounds `v` as [`DType::round`] does, but keeps an f32 value whole so that
/// an interpreter in f64 stays one. A quantized dtype rounds whole blocks:
/// see [`crate::round_values`].
pub fn round_to<F: Float>(dtype: DType, v: F) -> F {
    match dtype {
        DType::F32 => v,
        _ => F::from_f64(dtype.round(v.to_f64())),
    }
}

/// The bits of `x` rounded to bf16, to nearest even. A NaN stays a NaN,
/// made quiet.
pub fn to_bf16(x: f32) -> u16 {
    bf16_bits(x) as u16
}

/// The bits of `x` rounded to f16, to nearest even. Values beyond the f16
/// range become infinity and a NaN stays a NaN, made quiet.
pub fn to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let a = bits & 0x7FFF_FFFF;
    let half = match f32::from_bits(a) {
        v if v.is_nan() => 0x7E00,
        // The middle of 65504, the largest f16, and 65536 rounds up.
        v if v >= 65520.0 => 0x7C00,
        // Below 2^-14 an f16 is a whole number of 2^-24, which is also the
        // spacing of f32 from 0.5 to 1.
        v if v < f32::from_bits(0x3880_0000) => (v + 0.5).to_bits() - 0.5f32.to_bits(),
        // The exponent counts from -15 in place of -127. Rounding up the
        // largest fraction carries into it.
        _ => {
            let b = a - ((127 - 15) << 23);
            (b + 0xFFF + ((b >> 13) & 1)) >> 13
        }
    };
    sign | half as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_ir::f16_round;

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

    /// The error of `exp_f32(x)` in units of the last place of the true
    /// value, or `None` if both overflow, which f64 decides near the limit.
    fn exp_error(x: f32) -> Option<f64> {
        let (y, t) = (exp_f32(x), (x as f64).exp());
        if y.is_infinite() || (t as f32).is_infinite() {
            assert!(t > 3.4028234e38, "exp({x:e}) = {y:e}");
            return None;
        }
        // The spacing of f32 at `t`: 2^-149 below the normal numbers.
        let ulp = 2f64.powi((t.log2().floor() as i32).max(-126) - 23);
        Some((y as f64 - t).abs() / ulp)
    }

    /// The largest error that all 2^32 inputs gave, with room for an `exp`
    /// of f64 that rounds differently.
    const EXP_ULPS: f64 = 1.03;

    #[test]
    fn exp_f32_is_within_its_bound_of_the_true_value() {
        // The two inputs with the largest errors of all, then a sample.
        let worst = [f32::from_bits(0x426D_1550), f32::from_bits(0xC0BC_81C2)];
        let sample = (0..=u32::MAX).step_by(4099).map(f32::from_bits);
        let mut max = 0.0f64;
        for x in worst.into_iter().chain(sample).filter(|x| !x.is_nan()) {
            let e = exp_error(x).unwrap_or(0.0);
            assert!(e <= EXP_ULPS, "exp({x:e}) is off by {e} ulp");
            max = max.max(e);
        }
        assert!(max > 1.0, "the worst inputs are in the sample: {max}");
    }

    /// Every f32. Takes minutes: `cargo test -p frugl-interp exp -- --ignored`.
    #[test]
    #[ignore = "checks all 2^32 inputs"]
    fn exp_f32_is_within_its_bound_for_every_input() {
        for x in (0..=u32::MAX).map(f32::from_bits).filter(|x| !x.is_nan()) {
            let e = exp_error(x).unwrap_or(0.0);
            assert!(e <= EXP_ULPS, "exp({x:e}) is off by {e} ulp");
        }
    }

    #[test]
    fn exp_f32_of_special_values() {
        assert!(exp_f32(f32::NAN).is_nan());
        assert_eq!(exp_f32(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp_f32(f32::NEG_INFINITY), 0.0);
        assert_eq!((exp_f32(0.0), exp_f32(-0.0)), (1.0, 1.0));
        assert_eq!(exp_f32(1.0), std::f32::consts::E);
        // The largest finite result and the smallest one above zero.
        assert!(exp_f32(88.72283).is_finite() && exp_f32(88.72284).is_infinite());
        assert_eq!(exp_f32(-103.9).to_bits(), 1);
        assert_eq!(exp_f32(-104.5), 0.0);
        // It never decreases over a run of neighbors.
        let run = (0..2000).map(|i| exp_f32(f32::from_bits(1.0f32.to_bits() + i)));
        assert!(run.clone().zip(run.skip(1)).all(|(a, b)| a <= b));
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
        // Against the rounding of `round_to`, which scales and rounds.
        for bits in (0..u32::MAX).step_by(9973) {
            let x = f32::from_bits(bits);
            let r = f16_round(x);
            let h = to_f16(x);
            let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 0x3FF));
            let v = match e {
                0 => m * 2f32.powi(-24),
                31 if m > 0.0 => f32::NAN,
                31 => f32::INFINITY,
                _ => (1024.0 + m) * 2f32.powi(e - 25),
            };
            assert!(v == r.abs() || v.is_nan() && r.is_nan(), "{x:e} {h:x}");
            assert_eq!(h >> 15 == 1, x.is_sign_negative(), "{x:e}");
        }
    }
}
