//! `exp`, `log`, `sin`, `cos`, `tanh` and `pow` that give the same bits on
//! every computer.
//!
//! The functions of a C library differ in the last bit from one system to the
//! next, and with glibc even between two processors. A run that goes on on
//! another computer would then end with another model. These use only sums,
//! products and quotients, which IEEE 754 rounds the same everywhere.
//!
//! [`log`], [`sin`], [`cos`] and [`powf`] have the operations of `frugl_log`,
//! `frugl_sin` and `frugl_powf` in `frugl_rt.h` in the same order, so a
//! compiled step has the bits of the interpreter. They compute in f64 for a
//! result in f32, which is then nearly always the f32 closest to the true
//! value. A change here needs the same change there.
//!
//! [`ln`], [`exp`], [`pow`] and [`tanh`] are for constants and for an
//! interpreter in f64. They keep more digits than an f64 has, so that `10.0 **
//! 3.0` is 1000 and `log(8.0) / log(2.0)` is 3.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, LN_2, LOG2_E};

/// Adding and subtracting 1.5 * 2^52 rounds to the nearest integer, which is
/// then in the low bits of the sum.
const ROUND: f64 = 6755399441055744.0;

/// 2^k for `k` from -1022 to 1023.
fn pow2(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// `(k, m)` with `x` = 2^k * m and m between sqrt(1/2) and sqrt(2), for a
/// normal `x` above 0.
fn split(x: f64) -> (f64, f64) {
    const ROOT: u64 = 0x3FE6_A09E_667F_3BCD;
    let u = x.to_bits().wrapping_sub(ROOT);
    let m = f64::from_bits((u & 0xF_FFFF_FFFF_FFFF).wrapping_add(ROOT));
    (((u as i64 >> 52) as i32) as f64, m)
}

/// The natural logarithm of an f32 or of any normal f64.
pub fn log(x: f64) -> f64 {
    let (k, m) = split(x);
    // ln(m) is 2 * atanh(s).
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut p = 1.0 / 21.0;
    for n in [19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        p = p * z + 1.0 / n;
    }
    let p = 2.0 * s + 2.0 * s * z * p + k * LN_2;
    let p = if x == f64::INFINITY { x } else { p };
    let p = if x == 0.0 { -f64::INFINITY } else { p };
    if x >= 0.0 { p } else { f64::NAN }
}

/// `x * 2 / pi` less a multiple of 4, for an `x` of at most 29 significant
/// bits below 2^128. Each piece of 2 / pi has 24 bits, so its product with `x`
/// is exact and so is what is left of it.
fn quarters(x: f64) -> f64 {
    const PIECES: [f64; 8] = [
        10680707.0, 7228996.0, 1387004.0, 2578385.0, 16069853.0, 12639074.0, 9804092.0, 4427841.0,
    ];
    let (mut unit, mut sum) = (1.0, 0.0);
    for piece in PIECES {
        unit *= 1.0 / 16777216.0;
        let part = x * (piece * unit);
        sum += part - 4.0 * (part * 0.25).floor();
    }
    sum
}

/// The sine of `x + q * pi / 2`.
fn sin_at(x: f64, q: i32) -> f64 {
    let x = match x.abs() > 1e6 {
        true => {
            let head = f64::from(x as f32);
            (quarters(head) + quarters(x - head)) * FRAC_PI_2
        }
        false => x,
    };
    let t = x * FRAC_2_PI + ROUND;
    let k = t - ROUND;
    // The first two parts of pi / 2 have 33 bits, so their products are exact.
    let r = x - k * 1.5707963267341256 - k * 6.077100506303966e-11 - k * 2.0222662487959506e-21;
    let z = r * r;
    let n = (t.to_bits() as i32).wrapping_add(q);
    let mut s = -1.0 / 1307674368000.0;
    for c in [
        1.0 / 6227020800.0,
        -1.0 / 39916800.0,
        1.0 / 362880.0,
        -1.0 / 5040.0,
        1.0 / 120.0,
        -1.0 / 6.0,
        1.0,
    ] {
        s = s * z + c;
    }
    let mut c = 1.0 / 20922789888000.0;
    for d in [
        -1.0 / 87178291200.0,
        1.0 / 479001600.0,
        -1.0 / 3628800.0,
        1.0 / 40320.0,
        -1.0 / 720.0,
        1.0 / 24.0,
        -0.5,
        1.0,
    ] {
        c = c * z + d;
    }
    let s = if n & 1 != 0 { c } else { s * r };
    if n & 2 != 0 { -s } else { s }
}

/// The sine of an f32 or of any f64 below 2^128.
pub fn sin(x: f64) -> f64 {
    sin_at(x, 0)
}

/// The cosine, for the same `x` as [`sin`].
pub fn cos(x: f64) -> f64 {
    sin_at(x, 1)
}

/// `x` to the power `y` in f32, with the special cases of C's `powf`.
pub fn powf(x: f32, y: f32) -> f32 {
    let z = f64::from(y) * log(f64::from(x.abs()));
    // The result is 0 below -104 and infinite above 89.
    let z = z.clamp(-104.0, 89.0);
    let t = z * LOG2_E + ROUND;
    let r = z - (t - ROUND) * LN_2;
    let mut p = 1.0 / 39916800.0;
    for c in [
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
    ] {
        p = p * r + c;
    }
    let p = p * r * r + r;
    let s = f64::from_bits(t.to_bits().wrapping_add(1023) << 52);
    powers(f64::from(x), f64::from(y), s * p + s) as f32
}

/// `x` to the power `y`, given that of `|x|`, with the special cases of C's
/// `pow`.
fn powers(x: f64, y: f64, p: f64) -> f64 {
    let whole = y.trunc() == y;
    let odd = whole && (y * 0.5).trunc() != y * 0.5;
    let p = if x.abs() == 1.0 { 1.0 } else { p };
    let p = if x.is_sign_negative() && odd { -p } else { p };
    match (x, y) {
        _ if x == 1.0 || y == 0.0 => 1.0,
        _ if x.is_nan() || y.is_nan() => f64::NAN,
        _ if x < 0.0 && x != f64::NEG_INFINITY && !whole => f64::NAN,
        _ => p,
    }
}

/// `a + b` and what its rounding lost.
fn sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

/// `a * b` and what its rounding lost, for values far from the ends of the
/// range of f64.
fn product(a: f64, b: f64) -> (f64, f64) {
    // Each half has at most 26 bits, so the products of halves are exact.
    let halves = |x: f64| {
        let t = 134217729.0 * x;
        let high = t - (t - x);
        (high, x - high)
    };
    let (p, (a, c), (b, d)) = (a * b, halves(a), halves(b));
    (p, ((a * b - p) + a * d + c * b) + c * d)
}

/// The natural logarithm of an `x` above 0 as a sum of two numbers.
fn ln_parts(x: f64) -> (f64, f64) {
    let (x, below) = match x < f64::MIN_POSITIVE {
        true => (x * pow2(54), 54.0),
        false => (x, 0.0),
    };
    let (k, m) = split(x);
    let k = k - below;
    // ln(m) is 2 * (s + s^3 / 3 + s^5 / 5 ..) with s = (m - 1) / (m + 1).
    let (f, d) = (m - 1.0, m + 1.0);
    let s = f / d;
    let (p, e) = product(s, d);
    let s_low = ((f - p) - e - s * (m - (d - 1.0))) / d;
    let (z, z_low) = product(s, s);
    let (c, c_low) = product(z, s);
    let c_low = c_low + z_low * s + 3.0 * z * s_low;
    let (third, third_low) = product(c, 2.0 / 3.0);
    // The last product is what 2 / 3 loses as an f64.
    let third_low = third_low + c_low * (2.0 / 3.0) + c * 3.700743415417188e-17;
    let mut q = 1.0 / 23.0;
    for n in [21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0] {
        q = q * z + 1.0 / n;
    }
    let rest = 2.0 * c * z * q;
    // The first part of ln(2) has 32 bits, so its product with k is exact.
    let (a, a_low) = sum(k * 0.6931471803691238, 2.0 * s);
    let (b, b_low) = sum(a, third);
    let low = b_low + a_low + (k * 1.9082149292705877e-10 + (2.0 * s_low + third_low + rest));
    sum(b, low)
}

/// e to the power `x + low`, where `low` is far smaller than `x`.
fn exp_parts(x: f64, low: f64) -> f64 {
    // The result is 0 below -746 and infinite above 710. A softmax asks for
    // many such zeros, which take long to compute as subnormal numbers.
    if x < -746.0 {
        return 0.0;
    }
    let x = x.min(710.0);
    let k = (x * LOG2_E + ROUND) - ROUND;
    let (r, r_low) = sum(x - k * 0.6931471803691238, low - k * 1.9082149292705877e-10);
    let mut q = 1.0 / 87178291200.0;
    for c in [
        1.0 / 6227020800.0,
        1.0 / 479001600.0,
        1.0 / 39916800.0,
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
    ] {
        q = q * r + c;
    }
    let (z, z_low) = product(r, r);
    let (a, a_low) = sum(1.0, r);
    let (b, b_low) = sum(a, 0.5 * z);
    let y = b + (b_low + a_low + (r_low + r * r_low + 0.5 * z_low + z * r * q));
    // Two factors reach the ends of the range.
    let k = k as i64;
    y * pow2(k / 2) * pow2(k - k / 2)
}

/// The natural logarithm in f64.
pub fn ln(x: f64) -> f64 {
    match x {
        0.0 => f64::NEG_INFINITY,
        _ if x > 0.0 && x < f64::INFINITY => ln_parts(x).0,
        _ if x > 0.0 => x,
        _ => f64::NAN,
    }
}

/// e to the power `x` in f64.
pub fn exp(x: f64) -> f64 {
    match x.is_nan() {
        true => x,
        false => exp_parts(x, 0.0),
    }
}

/// `x` to the power `y` in f64, with the special cases of C's `pow`.
pub fn pow(x: f64, y: f64) -> f64 {
    let a = x.abs();
    let ends = a == 0.0 || a.is_infinite();
    let p = match ends || y.is_infinite() || x.is_nan() || y.is_nan() {
        true if (a > 1.0) == (y > 0.0) => f64::INFINITY,
        true => 0.0,
        false => {
            let (high, low) = ln_parts(a);
            // Beyond 2^20 the result is 0, 1 or infinite whatever is lost, and
            // the product could overflow.
            match (high * y).abs() < 1048576.0 && y.abs() < 1e300 {
                true => {
                    let (z, z_low) = product(high, y);
                    exp_parts(z, z_low + low * y)
                }
                false => exp_parts(high * y, 0.0),
            }
        }
    };
    powers(x, y, p)
}

/// The hyperbolic tangent in f64.
pub fn tanh(x: f64) -> f64 {
    let a = x.abs();
    let y = if a < 0.5 {
        let z = a * a;
        let mut s = 1.0 / 355687428096000.0;
        for n in [
            1307674368000.0,
            6227020800.0,
            39916800.0,
            362880.0,
            5040.0,
            120.0,
            6.0,
            1.0,
        ] {
            s = s * z + 1.0 / n;
        }
        let mut c = 1.0 / 20922789888000.0;
        for n in [
            87178291200.0,
            479001600.0,
            3628800.0,
            40320.0,
            720.0,
            24.0,
            2.0,
            1.0,
        ] {
            c = c * z + 1.0 / n;
        }
        a * (s / c)
    } else {
        1.0 - 2.0 / (exp(a + a) + 1.0)
    };
    y.copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of every size and sign, the same ones on every computer.
    fn numbers(n: usize) -> impl Iterator<Item = u64> {
        (1..=n as u64).map(|i| {
            let z = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^ (z >> 27)
        })
    }

    /// The hash of the bits that `f` gives, where every NaN is one.
    fn hash(values: impl Iterator<Item = f64>) -> u64 {
        values.fold(0xCBF2_9CE4_8422_2325, |h, v| {
            let bits = if v.is_nan() { 1 } else { v.to_bits() };
            (h ^ bits).wrapping_mul(0x0100_0000_01B3)
        })
    }

    /// The results are the same bits on every processor and system. If a
    /// change moves them on purpose, the test prints the new hashes.
    #[test]
    fn every_computer_gives_these_bits() {
        let f32s = || numbers(100_000).map(|z| f64::from(f32::from_bits(z as u32)));
        let f64s = || numbers(100_000).map(f64::from_bits);
        let near = || numbers(100_000).map(|z| (z >> 11) as f64 / 2f64.powi(53) * 40.0 - 20.0);
        let pairs = || numbers(100_000).map(|z| ((z >> 32) as u32, z as u32));
        let got = [
            hash(f32s().map(log)),
            hash(f32s().chain(near()).map(sin)),
            hash(f32s().chain(near()).map(cos)),
            hash(pairs().map(|(x, y)| {
                let y = (y as f32 / u32::MAX as f32 - 0.5) * 8.0;
                f64::from(powf(f32::from_bits(x & 0x7FFF_FFFF), y))
            })),
            hash(f64s().chain(near()).map(ln)),
            hash(f64s().chain(near()).map(exp)),
            hash(f64s().chain(near()).map(tanh)),
            hash(f64s().zip(near()).map(|(x, y)| pow(x.abs(), y))),
        ];
        let want = [
            0x818A_0A8F_1A04_71D1,
            0x3BD5_656E_D14E_5265,
            0xD780_109C_CC2A_9FFE,
            0xCF40_BB38_4161_8AE7,
            0xC731_3A98_0E49_A796,
            0xBEEA_841A_2AEA_64C4,
            0xF9C8_4AE4_6C97_122D,
            0xB37E_90C5_FB76_C1D6,
        ];
        assert_eq!(got, want, "{got:#x?}");
    }

    /// How many f64 lie between `a` and `b`.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn apart(a: f64, b: f64) -> u64 {
        match a == b || a.is_nan() && b.is_nan() {
            true => 0,
            false => (a.to_bits() as i64).abs_diff(b.to_bits() as i64),
        }
    }

    /// Next to glibc, which is itself off by up to one. The C libraries of other
    /// systems are off by more, and there the hashes above say enough.
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn they_are_close_to_the_c_library() {
        let check = |name: &str, x: f64, got: f64, want: f64, most: u64| {
            assert!(
                apart(got, want) <= most,
                "{name}({x:e}) is {got:e}, not {want:e}"
            );
        };
        for z in numbers(200_000) {
            let any = f64::from_bits(z);
            let near = (z >> 11) as f64 / 2f64.powi(53) * 40.0 - 20.0;
            for x in [any, near, near * 30.0] {
                check("ln", x, ln(x), x.ln(), 1);
                check("exp", x, exp(x), x.exp(), 1);
                check("tanh", x, tanh(x), x.tanh(), 4);
                check("pow", x, pow(x.abs(), near), x.abs().powf(near), 1);
            }
            let x = f32::from_bits(z as u32);
            let wide = f64::from(x);
            let close = |a: f64, b: f64| (a - b).abs() < 1e-13 || a.is_nan() && b.is_nan();
            assert!(close(sin(wide), wide.sin()), "sin({x:e})");
            assert!(close(cos(wide), wide.cos()), "cos({x:e})");
            assert!(
                close(sin(near * 1e9), (near * 1e9).sin()),
                "sin({near:e}e9)"
            );
            // One f32 apart at most, as both round once.
            let same = |a: f32, b: f64| {
                let b = b as f32;
                a == b || a.is_nan() && b.is_nan() || a.to_bits().abs_diff(b.to_bits()) <= 1
            };
            assert!(same(log(wide) as f32, wide.ln()), "log({x:e})");
            let y = near as f32 / 4.0;
            let want = wide.powf(f64::from(y));
            assert!(same(powf(x, y), want), "{x:e} to the power {y:e}");
        }
    }

    #[test]
    fn round_numbers_stay_round() {
        for n in 0..=22 {
            assert_eq!(pow(10.0, f64::from(n)), format!("1e{n}").parse().unwrap());
        }
        for n in 1..1000 {
            let x = f64::from(n);
            assert_eq!(pow(x * x, 0.5), x);
            assert_eq!(pow(x, 3.0), x * x * x);
        }
        assert_eq!(ln(8.0) / ln(2.0), 3.0);
        assert_eq!(
            (exp(0.0), exp(1.0), ln(1.0)),
            (1.0, std::f64::consts::E, 0.0)
        );
        assert_eq!((sin(0.0), cos(0.0), tanh(0.0)), (0.0, 1.0, 0.0));
        assert_eq!([sin(-0.0), tanh(-0.0)].map(f64::to_bits), [1 << 63; 2]);
    }

    /// The special cases of C's `pow`.
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn powers_at_the_ends() {
        let all = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.0,
            -2.0,
            3.0,
            -3.0,
            1e30,
            -1e30,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
        for (x, y) in all.iter().flat_map(|x| all.map(|y| (*x, y))) {
            assert!(
                same(pow(x, y), x.powf(y)),
                "{x} to the power {y}: {}",
                pow(x, y)
            );
            let (a, b) = (x as f32, y as f32);
            let (got, want) = (powf(a, b), a.powf(b));
            assert!(same(got.into(), want.into()), "{a} to the power {b}: {got}");
        }
    }
}
