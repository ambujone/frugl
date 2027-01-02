//! Elements of buffers as registers hold them and back, with the rules of
//! `frugl_rt.h` in the C backend.

use frugl_ir::{DType, QBLOCK, fp4_code};

/// The memory of a buffer: where its elements start and, for a quantized
/// one, its scales.
#[derive(Copy, Clone)]
pub struct Mem {
    pub dtype: DType,
    pub data: *mut u8,
    pub scales: *const u16,
}

pub fn bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    let rounded = (u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16) as u16;
    if x.is_nan() {
        ((u >> 16) | 0x40) as u16
    } else {
        rounded
    }
}

pub fn f16(h: u16) -> f32 {
    let (s, e, m) = (
        (h as u32 & 0x8000) << 16,
        h as u32 >> 10 & 0x1F,
        h as u32 & 0x3FF,
    );
    match e {
        0x1F => f32::from_bits(s | 0x7F80_0000 | m << 13),
        // Zero or subnormal: a multiple of 2^-24, which f32 holds exactly.
        0 => f32::from_bits(s | (m as f32 * 2f32.powi(-24)).to_bits()),
        _ => f32::from_bits(s | (e + 112) << 23 | m << 13),
    }
}

fn to_f16(x: f32) -> u16 {
    let u = x.to_bits();
    let (s, a) = ((u >> 16) as u16 & 0x8000, u & 0x7FFF_FFFF);
    if x.is_nan() {
        return s | 0x7E00 | (a >> 13 & 0x3FF) as u16;
    }
    if a >= 0x477F_F000 {
        return s | 0x7C00;
    }
    if a >= 0x3880_0000 {
        let a = a - (112 << 23);
        return s | ((a + 0xFFF + (a >> 13 & 1)) >> 13) as u16;
    }
    s | (x.abs() * 2f32.powi(24)).round_ties_even() as u16
}

impl Mem {
    /// Calls `f` with a function that gives the bits of the register that
    /// loads element `i`. Each dtype gets its own copy of `f`, so a loop in
    /// it has no branch on the dtype.
    ///
    /// # Safety
    ///
    /// `f` may only ask for elements of the buffer.
    #[inline(always)]
    pub unsafe fn loads(self, f: impl Loads) {
        let (p, s) = (self.data.cast_const(), self.scales);
        // SAFETY: the caller asks for elements of the buffer, which hold
        // values of its dtype.
        unsafe {
            match self.dtype {
                DType::F32 | DType::I32 => f.run(
                    #[inline(always)]
                    |i| *p.cast::<u32>().offset(i),
                ),
                DType::Bool => f.run(
                    #[inline(always)]
                    |i| *p.offset(i) as u32,
                ),
                DType::BF16 => f.run(
                    #[inline(always)]
                    |i| bf16(*p.cast::<u16>().offset(i)).to_bits(),
                ),
                DType::F16 => f.run(
                    #[inline(always)]
                    |i| f16(*p.cast::<u16>().offset(i)).to_bits(),
                ),
                DType::I8 => f.run(
                    #[inline(always)]
                    |i| (*p.cast::<i8>().offset(i) as f32).to_bits(),
                ),
                DType::Q8 => f.run(
                    #[inline(always)]
                    |i| {
                        let i = i as usize;
                        (*p.cast::<i8>().add(i) as f32 * bf16(*s.add(i / QBLOCK))).to_bits()
                    },
                ),
                DType::Q4 => f.run(
                    #[inline(always)]
                    |i| {
                        const HALF: usize = QBLOCK / 2;
                        let i = i as usize;
                        let b = *p.add(i / QBLOCK * HALF + i % HALF);
                        let q = if i % QBLOCK < HALF { b & 15 } else { b >> 4 };
                        ((q as i32 - 8) as f32 * bf16(*s.add(i / QBLOCK))).to_bits()
                    },
                ),
                DType::Ternary => f.run(
                    #[inline(always)]
                    |i| {
                        let i = i as usize;
                        let q = *p.add(i / 4) >> (i % 4 * 2) & 3;
                        let s = f16(*s.add(i / DType::Ternary.block()));
                        ((q as i32 - 1) as f32 * s).to_bits()
                    },
                ),
                DType::Fp4 => f.run(
                    #[inline(always)]
                    |i| {
                        const HALF: usize = QBLOCK / 2;
                        let i = i as usize;
                        let b = *p.add(i / QBLOCK * HALF + i % HALF);
                        let q = if i % QBLOCK < HALF { b & 15 } else { b >> 4 };
                        (fp4_code(q) as f32 * bf16(*s.add(i / QBLOCK))).to_bits()
                    },
                ),
            }
        }
    }

    /// Writes a register with the bits `v` to element `i`.
    ///
    /// # Safety
    ///
    /// `i` must be an element of the buffer.
    #[inline(always)]
    pub unsafe fn store(self, i: isize, v: u32) {
        let (p, x) = (self.data, f32::from_bits(v));
        // SAFETY: the caller gives an element of the buffer.
        unsafe {
            match self.dtype {
                DType::F32 | DType::I32 => *p.cast::<u32>().offset(i) = v,
                DType::Bool => *p.offset(i) = v as u8,
                DType::BF16 => *p.cast::<u16>().offset(i) = to_bf16(x),
                DType::F16 => *p.cast::<u16>().offset(i) = to_f16(x),
                DType::I8 => *p.cast::<i8>().offset(i) = x as i8,
                DType::Q8 | DType::Q4 | DType::Ternary | DType::Fp4 => {
                    unreachable!("no kernel stores {}", self.dtype)
                }
            }
        }
    }
}

/// What [`Mem::loads`] runs with the loads of one dtype.
pub trait Loads {
    /// # Safety
    ///
    /// `at` reads memory, so it may only get elements of the buffer.
    unsafe fn run(self, at: impl Fn(isize) -> u32);
}

/// The IR's max: a NaN operand gives the other one and -0 is below +0.
#[inline(always)]
pub fn max(x: f32, y: f32) -> f32 {
    let other = if x > y || y.is_nan() { x } else { y };
    let same = f32::from_bits(x.to_bits() & y.to_bits());
    if x == y { same } else { other }
}

/// The IR's min, with the rules of [`max`].
#[inline(always)]
pub fn min(x: f32, y: f32) -> f32 {
    let other = if x < y || y.is_nan() { x } else { y };
    let same = f32::from_bits(x.to_bits() | y.to_bits());
    if x == y { same } else { other }
}

/// `frugl_interp::tanh_f32` with the same bits. It reads the integer `k`
/// from the bits of the rounded sum, which vectorizes.
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let sign = x.to_bits() & 0x8000_0000;
    let a = f32::from_bits(x.to_bits() & 0x7FFF_FFFF);
    let c = if a < 10.0 { a } else { 10.0 };
    let z = c * c;
    let q = -0.3333333
        + z * (0.1333325
            + z * (-0.05394772 + z * (0.021682266 + z * (-0.008081051 + z * 0.002015633))));
    let low = c + c * (z * q);
    let t = c + c;
    const ROUND: f32 = 12582912.0;
    let sum = t * std::f32::consts::LOG2_E + ROUND;
    let k = sum - ROUND;
    let r = (t - k * 0.6933594) + k * 0.00021219444;
    let p = 0.5
        + r * (0.16666667
            + r * (0.041666467 + r * (0.008333286 + r * (0.001393365 + r * 0.00019907583))));
    let two_k = f32::from_bits((sum.to_bits().wrapping_sub(ROUND.to_bits()) + 127) << 23);
    let e = (1.0 + (r + r * r * p)) * two_k;
    let high = 1.0 - 2.0 / (e + 1.0);
    let y = f32::from_bits((if c < 0.625 { low } else { high }).to_bits() | sign);
    if x.is_nan() { x } else { y }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_interp::Float;

    /// Values of every size, with the edges of the storage formats.
    fn values() -> impl Iterator<Item = f32> {
        (0..=u32::MAX).step_by(65_521).map(f32::from_bits).chain([
            0.0,
            -0.0,
            1.0,
            65519.0,
            65520.0,
            65536.0,
            3.3e38,
            f32::MAX,
            f32::INFINITY,
        ])
    }

    fn same(x: f32, y: f32) -> bool {
        x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan()
    }

    #[test]
    fn conversions_match_the_interpreter() {
        for x in values() {
            let (b, f) = (frugl_interp::to_bf16(x), frugl_interp::to_f16(x));
            assert!(same(bf16(to_bf16(x)), bf16(b)), "{x:e}");
            assert!(same(f16(to_f16(x)), f16(f)), "{x:e}");
        }
        for h in 0..=u16::MAX {
            let (b, f) = (bf16(h), f16(h));
            assert!(b.is_nan() || to_bf16(b) == h, "{h:#x}");
            assert!(f.is_nan() || to_f16(f) == h, "{h:#x}");
        }
    }

    #[test]
    fn tanh_max_and_min_match_the_interpreter() {
        for x in values() {
            assert!(same(tanh(x), frugl_interp::tanh_f32(x)), "tanh({x:e})");
            for y in [x, -x, 0.0, -0.0, 1.5, f32::NAN, f32::NEG_INFINITY] {
                assert!(same(max(x, y), Float::max(x, y)), "max({x:e}, {y:e})");
                assert!(same(min(x, y), Float::min(x, y)), "min({x:e}, {y:e})");
            }
        }
    }
}
