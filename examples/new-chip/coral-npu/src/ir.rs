//! The code of one pass as values that are each computed once, before they
//! get registers. The functions of frugl become sums and products here.
//!
//! A value is either the same for all elements of a vector (`vec` is false)
//! and lives in an `x` or `f` register, or it is a vector. Each value has a
//! level: the number of inner loops of the pass that it changes in, so it is
//! computed outside of the loops that it does not change in.

use frugl_ir::{BinaryOp, UnaryOp};
use std::collections::HashMap;

pub type Val = usize;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Ty {
    F,
    I,
    /// 0 or 1 in an `x` register, or a mask.
    B,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Bin {
    FAdd,
    FSub,
    FMul,
    FDiv,
    FMax,
    FMin,
    FEq,
    FNe,
    FLt,
    FLe,
    IAdd,
    ISub,
    IMul,
    IMulhu,
    IAnd,
    IXor,
    IMax,
    IMin,
    IEq,
    INe,
    ILt,
    ILe,
    BAnd,
    BOr,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Un {
    Sqrt,
    Abs,
    Neg,
    /// Toward zero, as an `I`.
    Trunc,
    ToF,
    BitsF,
    BitsI,
    Not,
    Shl(u32),
    Shr(u32),
    Sra(u32),
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Op {
    ConstF(u32),
    ConstI(i32),
    /// The result of a reduction of an earlier pass.
    Acc(usize),
    /// A register that each loop moves by a constant: an address or an index.
    Iv(usize),
    /// The number of each element in its vector.
    Vid,
    /// `stride` is the byte stride between the elements of a vector if they
    /// do not lie next to each other.
    Load {
        addr: Val,
        off: i32,
        stride: Option<Val>,
        byte: bool,
    },
    /// Elements at the byte offsets `idx` from `base`.
    LoadX {
        base: Val,
        idx: Val,
    },
    Bin(Bin, Val, Val),
    /// `a * b + c`, or `c - a * b` if the flag is set.
    Fma(bool, Val, Val, Val),
    Un(Un, Val),
    /// `c ? a : b`, or `c ? b : a` if the flag is set.
    Sel(bool, Val, Val, Val),
    Splat(Val),
    /// Traps if an index is not below the bound.
    Check(Val, Val),
}

impl Op {
    pub fn args(&self) -> Vec<Val> {
        match *self {
            Op::ConstF(_) | Op::ConstI(_) | Op::Acc(_) | Op::Iv(_) | Op::Vid => vec![],
            Op::Load { addr, stride, .. } => [addr].into_iter().chain(stride).collect(),
            Op::LoadX { base, idx } => vec![base, idx],
            Op::Bin(_, a, b) | Op::Check(a, b) => vec![a, b],
            Op::Fma(_, a, b, c) | Op::Sel(_, a, b, c) => vec![a, b, c],
            Op::Un(_, a) | Op::Splat(a) => vec![a],
        }
    }

    pub fn is_const(&self) -> bool {
        matches!(self, Op::ConstF(_) | Op::ConstI(_))
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub ty: Ty,
    pub vec: bool,
    pub level: usize,
}

#[derive(Default)]
pub struct Ir {
    pub nodes: Vec<Node>,
    pub seen: HashMap<Op, Val>,
    /// The number of inner loops, which is the level of every vector.
    pub depth: usize,
}

impl Ir {
    /// Adds a value that nothing here can work out from its operands.
    pub fn leaf(&mut self, op: Op, ty: Ty, vec: bool, level: usize) -> Val {
        if let Some(&v) = self.seen.get(&op) {
            return v;
        }
        self.nodes.push(Node { op, ty, vec, level });
        // A product that adds writes over a splat, so each has its own.
        if !matches!(op, Op::Splat(_)) {
            self.seen.insert(op, self.nodes.len() - 1);
        }
        self.nodes.len() - 1
    }

    /// Adds a value that is as varying as its operands.
    fn op(&mut self, op: Op, ty: Ty) -> Val {
        let args = op.args();
        let vec = args.iter().any(|&a| self.nodes[a].vec);
        let level = args.iter().map(|&a| self.nodes[a].level).max().unwrap_or(0);
        self.leaf(op, ty, vec, if vec { self.depth } else { level })
    }

    pub fn vec(&self, v: Val) -> bool {
        self.nodes[v].vec
    }

    pub fn f(&mut self, c: f32) -> Val {
        self.leaf(Op::ConstF(c.to_bits()), Ty::F, false, 0)
    }

    pub fn i(&mut self, c: i32) -> Val {
        self.leaf(Op::ConstI(c), Ty::I, false, 0)
    }

    fn as_f(&self, v: Val) -> Option<f32> {
        match self.nodes[v].op {
            Op::ConstF(b) => Some(f32::from_bits(b)),
            _ => None,
        }
    }

    fn as_i(&self, v: Val) -> Option<i32> {
        match self.nodes[v].op {
            Op::ConstI(c) => Some(c),
            _ => None,
        }
    }

    /// `v` as a vector.
    pub fn wide(&mut self, v: Val) -> Val {
        if self.vec(v) {
            return v;
        }
        let ty = self.nodes[v].ty;
        self.leaf(Op::Splat(v), ty, true, self.depth)
    }

    pub fn bin(&mut self, k: Bin, mut a: Val, mut b: Val) -> Val {
        use Bin::*;
        if let (Some(x), Some(y)) = (self.as_f(a), self.as_f(b)) {
            match k {
                FAdd => return self.f(x + y),
                FSub => return self.f(x - y),
                FMul => return self.f(x * y),
                FDiv => return self.f(x / y),
                _ => {}
            }
        }
        if let (Some(x), Some(y)) = (self.as_i(a), self.as_i(b)) {
            match k {
                IAdd => return self.i(x.wrapping_add(y)),
                ISub => return self.i(x.wrapping_sub(y)),
                IMul => return self.i(x.wrapping_mul(y)),
                _ => {}
            }
        }
        let same = matches!(
            k,
            FAdd | FMul
                | FMax
                | FMin
                | FEq
                | FNe
                | IAdd
                | IMul
                | IMulhu
                | IAnd
                | IXor
                | IMax
                | IMin
                | IEq
                | INe
                | BAnd
                | BOr
        );
        // The scalar operand of a vector instruction is its second one.
        if same && (!self.vec(a) && self.vec(b) || self.vec(a) == self.vec(b) && a > b) {
            (a, b) = (b, a);
        }
        if same && self.nodes[a].op.is_const() && !self.vec(b) {
            (a, b) = (b, a);
        }
        match (k, self.as_i(b), self.as_f(b)) {
            (IAdd | IXor, Some(0), _) => return a,
            (IMul, Some(c), _) if c > 0 && c & (c - 1) == 0 => {
                return self.un(Un::Shl(c.trailing_zeros()), a);
            }
            (FMul, _, Some(1.0)) => return a,
            // After the first sum with 0 no zero is negative.
            (FAdd, _, Some(0.0)) => {
                if let Op::Bin(FAdd, _, z) = self.nodes[a].op
                    && self.as_f(z) == Some(0.0)
                {
                    return a;
                }
            }
            _ => {}
        }
        if self.vec(a) != self.vec(b) && matches!(k, BAnd | BOr)
            || k == ILe && !self.vec(a) && self.vec(b)
        {
            (a, b) = (self.wide(a), self.wide(b));
        }
        let ty = match k {
            FAdd | FSub | FMul | FDiv | FMax | FMin => Ty::F,
            FEq | FNe | FLt | FLe | IEq | INe | ILt | ILe | BAnd | BOr => Ty::B,
            _ => Ty::I,
        };
        self.op(Op::Bin(k, a, b), ty)
    }

    pub fn un(&mut self, k: Un, a: Val) -> Val {
        if let Some(c) = self.as_i(a) {
            match k {
                Un::Shl(n) => return self.i(c.wrapping_shl(n)),
                Un::ToF => return self.f(c as f32),
                _ => {}
            }
        }
        if k == Un::Shl(0) {
            return a;
        }
        let ty = match k {
            Un::Sqrt | Un::Abs | Un::Neg | Un::ToF | Un::BitsF => Ty::F,
            Un::Not => Ty::B,
            _ => Ty::I,
        };
        self.op(Op::Un(k, a), ty)
    }

    pub fn sel(&mut self, c: Val, a: Val, b: Val) -> Val {
        if a == b {
            return a;
        }
        let ty = self.nodes[a].ty;
        if !(self.vec(c) || self.vec(a) || self.vec(b)) {
            return self.op(Op::Sel(false, c, a, b), ty);
        }
        let c = self.wide(c);
        if ty == Ty::B {
            let (na, nb) = (self.bin(Bin::BAnd, c, a), self.un(Un::Not, c));
            let nb = self.bin(Bin::BAnd, nb, b);
            return self.bin(Bin::BOr, na, nb);
        }
        // A merge takes a scalar only where the mask is set.
        if self.vec(a) && !self.vec(b) {
            return self.op(Op::Sel(true, c, b, a), ty);
        }
        let b = self.wide(b);
        self.op(Op::Sel(false, c, a, b), ty)
    }

    /// `a * b + c`, or `c - a * b` if `neg`, rounded once if that takes no
    /// more instructions.
    pub fn fma(&mut self, neg: bool, mut a: Val, mut b: Val, c: Val) -> Val {
        if self.vec(a) && !self.vec(b) {
            (a, b) = (b, a);
        }
        let vec = self.vec(b) || self.vec(c);
        if vec && !(self.vec(b) && self.vec(c)) {
            let p = self.bin(Bin::FMul, a, b);
            return match neg {
                true => self.bin(Bin::FSub, c, p),
                false => self.bin(Bin::FAdd, p, c),
            };
        }
        self.op(Op::Fma(neg, a, b, c), Ty::F)
    }

    pub fn add(&mut self, a: Val, b: Val) -> Val {
        self.bin(Bin::FAdd, a, b)
    }

    pub fn sub(&mut self, a: Val, b: Val) -> Val {
        self.bin(Bin::FSub, a, b)
    }

    pub fn mul(&mut self, a: Val, b: Val) -> Val {
        self.bin(Bin::FMul, a, b)
    }

    fn mulc(&mut self, a: Val, c: f32) -> Val {
        let c = self.f(c);
        self.mul(a, c)
    }

    fn addc(&mut self, a: Val, c: f32) -> Val {
        let c = self.f(c);
        self.add(a, c)
    }

    fn iaddc(&mut self, a: Val, c: i32) -> Val {
        let c = self.i(c);
        self.bin(Bin::IAdd, a, c)
    }

    /// `c[0] + c[1] * x + ..`.
    fn poly(&mut self, x: Val, c: &[f32]) -> Val {
        let (last, rest) = c.split_last().unwrap();
        let mut p = self.f(*last);
        for &c in rest.iter().rev() {
            let c = self.f(c);
            p = self.fma(false, p, x, c);
        }
        p
    }

    /// `x`, or `c` where `x` is on the far side of it. A NaN stays.
    fn clamp(&mut self, x: Val, c: f32, low: bool) -> Val {
        let c = self.f(c);
        let far = if low {
            self.bin(Bin::FLt, x, c)
        } else {
            self.bin(Bin::FLt, c, x)
        };
        self.sel(far, c, x)
    }

    /// The integer nearest to `x`, twice: in the low bits of an `I` and as an
    /// `F`. The simulator truncates in `vfcvt.x.f.v`, so a sum rounds here.
    fn round(&mut self, x: Val) -> (Val, Val) {
        const ROUND: f32 = 12_582_912.0;
        let t = self.addc(x, ROUND);
        let round = self.f(ROUND);
        let n = self.sub(t, round);
        (self.un(Un::BitsI, t), n)
    }

    /// `(k, r)` with `x` = k * ln(2) + r and k at most `most`. Only the low
    /// bits of k are right.
    fn ln2s(&mut self, x: Val, most: f32) -> (Val, Val) {
        let t = self.mulc(x, std::f32::consts::LOG2_E);
        let most = self.f(most);
        let t = self.bin(Bin::FMin, t, most);
        let (k, n) = self.round(t);
        let (high, low) = (self.f(0.693_359_4), self.f(-2.121_944_4e-4));
        let r = self.fma(true, n, high, x);
        (k, self.fma(true, n, low, r))
    }

    /// 2^(k + plus).
    fn pow2(&mut self, k: Val, plus: i32) -> Val {
        let e = self.iaddc(k, plus + 127);
        let e = self.un(Un::Shl(23), e);
        self.un(Un::BitsF, e)
    }

    /// e to the power `x + low`, with a `low` far smaller than `x`.
    fn exp_sum(&mut self, x: Val, low: Option<Val>) -> Val {
        // Here k is -126, which makes the power of two below a 0. So a result
        // below 2^-126 is 0.
        let x = self.clamp(x, -87.33, true);
        let (k, r) = self.ln2s(x, 128.0);
        let r = low.map_or(r, |l| self.add(r, l));
        let c = [
            1.0,
            1.0,
            0.499_992_3,
            0.166_671_14,
            0.041_890_163,
            0.008_312_522,
        ];
        let p = self.poly(r, &c);
        // k can be 128, so one of its twos goes to p.
        let p = self.add(p, p);
        let s = self.pow2(k, -1);
        self.mul(p, s)
    }

    pub fn exp(&mut self, x: Val) -> Val {
        self.exp_sum(x, None)
    }

    /// With t = e^2x - 1 it is t / (t + 2), which keeps all digits near 0.
    fn tanh(&mut self, x: Val) -> Val {
        let x = self.add(x, x);
        let x = self.clamp(x, -20.0, true);
        let x = self.clamp(x, 20.0, false);
        let (k, r) = self.ln2s(x, 40.0);
        let c = [
            0.499_999_94,
            0.166_665_21,
            0.041_668_39,
            0.008_368_717_5,
            0.001_381_459_5,
        ];
        let q = self.poly(r, &c);
        let q = self.mul(q, r);
        let p = self.fma(false, q, r, r);
        let s = self.pow2(k, 0);
        let one = self.f(1.0);
        let less = self.sub(s, one);
        let t = self.fma(false, p, s, less);
        let two = self.addc(t, 2.0);
        self.bin(Bin::FDiv, t, two)
    }

    /// `(k, f)` with `x` = 2^k * (1 + f) and 1 + f between sqrt(1/2) and
    /// sqrt(2), for an `x` above 0.
    fn split(&mut self, x: Val) -> (Val, Val) {
        const ROOT: i32 = 0x3F35_04F3;
        let least = self.f(f32::MIN_POSITIVE);
        let small = self.bin(Bin::FLt, x, least);
        let up = self.mulc(x, (1 << 25) as f32);
        let x = self.sel(small, up, x);
        let (a, b) = (self.i(-25), self.i(0));
        let less = self.sel(small, a, b);
        let u = self.un(Un::BitsI, x);
        let u = self.iaddc(u, -ROOT);
        let k = self.un(Un::Sra(23), u);
        let k = self.bin(Bin::IAdd, k, less);
        let mask = self.i(0x7F_FFFF);
        let m = self.bin(Bin::IAnd, u, mask);
        let m = self.iaddc(m, ROOT);
        let m = self.un(Un::BitsF, m);
        (self.un(Un::ToF, k), self.addc(m, -1.0))
    }

    /// `(s, z * (..))` with ln(1 + f) = 2 * s + s * z * (..), z = s * s and
    /// s = f / (2 + f).
    fn atanh(&mut self, f: Val) -> (Val, Val) {
        let d = self.addc(f, 2.0);
        let s = self.bin(Bin::FDiv, f, d);
        let z = self.mul(s, s);
        let p = self.poly(z, &[0.666_666_6, 0.400_009_72, 0.284_987_87, 0.242_790_79]);
        (s, self.mul(z, p))
    }

    fn log(&mut self, x: Val) -> Val {
        let (k, f) = self.split(x);
        let (s, r) = self.atanh(f);
        let half = self.mulc(f, 0.5);
        let half = self.mul(half, f);
        let y = self.add(half, r);
        let y = self.mul(s, y);
        let (high, low) = (self.f(0.693_138_1), self.f(9.058_001e-6));
        let y = self.fma(false, k, low, y);
        let y = self.sub(y, half);
        let y = self.add(y, f);
        let y = self.fma(false, k, high, y);
        let inf = self.f(f32::INFINITY);
        let below = self.bin(Bin::FLt, x, inf);
        let y = self.sel(below, y, x);
        let (zero, none) = (self.f(0.0), self.f(f32::NEG_INFINITY));
        let is0 = self.bin(Bin::FEq, x, zero);
        let y = self.sel(is0, none, y);
        let neg = self.bin(Bin::FLt, x, zero);
        let nan = self.f(f32::NAN);
        self.sel(neg, nan, y)
    }

    /// The sine of `x + q * pi / 2`, for an `x` up to 5 * 10^6 or so.
    fn sin(&mut self, x: Val, q: i32) -> Val {
        let t = self.mulc(x, std::f32::consts::FRAC_2_PI);
        let (k, n) = self.round(t);
        let mut r = x;
        // The products are not rounded, so the first difference is exact.
        for part in [1.570_796_4, -4.371_139e-8, -1.715_124_5e-15] {
            let part = self.f(part);
            r = self.fma(true, n, part, r);
        }
        let z = self.mul(r, r);
        let s = self.poly(z, &[-0.166_666_55, 0.008_332_161, -1.951_529_6e-4]);
        let s = self.mul(s, z);
        let s = self.fma(false, s, r, r);
        let c = self.poly(
            z,
            &[1.0, -0.5, 0.041_666_646, -0.001_388_731_6, 2.443_315_7e-5],
        );
        let k = self.iaddc(k, q);
        let (one, two, zero) = (self.i(1), self.i(2), self.i(0));
        let odd = self.bin(Bin::IAnd, k, one);
        let odd = self.bin(Bin::INe, odd, zero);
        let y = self.sel(odd, c, s);
        let sign = self.bin(Bin::IAnd, k, two);
        let sign = self.un(Un::Shl(30), sign);
        let y = self.un(Un::BitsI, y);
        let y = self.bin(Bin::IXor, y, sign);
        self.un(Un::BitsF, y)
    }

    pub fn unary(&mut self, op: UnaryOp, x: Val) -> Val {
        match op {
            UnaryOp::Neg => self.un(Un::Neg, x),
            UnaryOp::Abs => self.un(Un::Abs, x),
            UnaryOp::Exp => self.exp(x),
            UnaryOp::Log => self.log(x),
            UnaryOp::Sqrt => self.un(Un::Sqrt, x),
            UnaryOp::Rsqrt => {
                let (one, r) = (self.f(1.0), self.un(Un::Sqrt, x));
                self.bin(Bin::FDiv, one, r)
            }
            UnaryOp::Recip => {
                let one = self.f(1.0);
                self.bin(Bin::FDiv, one, x)
            }
            UnaryOp::Tanh => self.tanh(x),
            UnaryOp::Sin => self.sin(x, 0),
            UnaryOp::Cos => self.sin(x, 1),
        }
    }

    /// `x` to the power `y` with the special cases of C's `powf`. It takes
    /// the logarithm as a sum of two numbers, since the exponential makes an
    /// error in it as many times larger as the logarithm is.
    fn pow(&mut self, x: Val, y: Val) -> Val {
        match self.as_f(y) {
            Some(2.0) => return self.mul(x, x),
            Some(1.0) => return x,
            Some(-1.0) => return self.unary(UnaryOp::Recip, x),
            Some(0.0) => return self.f(1.0),
            _ => {}
        }
        let (zero, one, inf) = (self.f(0.0), self.f(1.0), self.f(f32::INFINITY));
        let a = self.un(Un::Abs, x);
        let (k, f) = self.split(a);
        // s and what the quotient lost.
        let (s, r) = self.atanh(f);
        let d = self.addc(f, 2.0);
        let two = self.f(2.0);
        let d_low = self.sub(d, two);
        let d_low = self.sub(f, d_low);
        let e = self.fma(true, s, d, f);
        let e = self.fma(true, s, d_low, e);
        let s_low = self.bin(Bin::FDiv, e, d);
        // The first part of ln(2) has 16 bits, so its product with k is exact.
        let (h, l) = (self.f(0.693_145_75), self.f(1.428_606_8e-6));
        let high = self.mul(k, h);
        let s2 = self.add(s, s);
        let sum = self.add(high, s2);
        // |high| is 0 or above |s2|, so this is what the sum lost.
        let lost = self.sub(sum, high);
        let lost = self.sub(s2, lost);
        let low = self.fma(false, s, r, lost);
        let low = self.fma(false, s_low, two, low);
        let low = self.fma(false, k, l, low);
        // The ends of the range.
        let none = self.f(f32::NEG_INFINITY);
        let is0 = self.bin(Bin::FEq, a, zero);
        let sum = self.sel(is0, none, sum);
        let fin = self.bin(Bin::FLt, a, inf);
        let sum = self.sel(fin, sum, a);
        let z = self.mul(y, sum);
        let neg = self.un(Un::Neg, z);
        let z_low = self.fma(false, y, sum, neg);
        let z_low = self.fma(false, y, low, z_low);
        let size = self.un(Un::Abs, z);
        let most = self.f(200.0);
        let near = self.bin(Bin::FLt, size, most);
        let z_low = self.sel(near, z_low, zero);
        let p = self.exp_sum(z, Some(z_low));
        let is1 = self.bin(Bin::FEq, a, one);
        let p = self.sel(is1, one, p);
        // The sign, for whole numbers y. All from 2^24 on are even.
        let t = self.un(Un::Trunc, y);
        let back = self.un(Un::ToF, t);
        let whole = self.bin(Bin::FEq, back, y);
        let y_size = self.un(Un::Abs, y);
        let big = self.f(16_777_216.0);
        let small = self.bin(Bin::FLt, y_size, big);
        let (i0, i1) = (self.i(0), self.i(1));
        let bit = self.bin(Bin::IAnd, t, i1);
        let bit = self.bin(Bin::INe, bit, i0);
        let odd = self.bin(Bin::BAnd, bit, whole);
        let odd = self.bin(Bin::BAnd, odd, small);
        let bits = self.un(Un::BitsI, x);
        let minus = self.bin(Bin::ILt, bits, i0);
        let flip = self.bin(Bin::BAnd, odd, minus);
        let np = self.un(Un::Neg, p);
        let p = self.sel(flip, np, p);
        // A negative x to a power that is no whole number.
        let rest = self.un(Un::Not, whole);
        let rest = self.bin(Bin::BAnd, rest, small);
        let below = self.bin(Bin::FLt, x, zero);
        let rest = self.bin(Bin::BAnd, rest, below);
        let rest = self.bin(Bin::BAnd, rest, fin);
        let nan = self.f(f32::NAN);
        let p = self.sel(rest, nan, p);
        // 1 whatever the other one is, else a NaN stays one.
        let (nx, ny) = (self.bin(Bin::FNe, x, x), self.bin(Bin::FNe, y, y));
        let any = self.bin(Bin::BOr, nx, ny);
        let p = self.sel(any, nan, p);
        let (x1, y0) = (self.bin(Bin::FEq, x, one), self.bin(Bin::FEq, y, zero));
        let any = self.bin(Bin::BOr, x1, y0);
        self.sel(any, one, p)
    }

    pub fn binary(&mut self, op: BinaryOp, a: Val, b: Val) -> Result<Val, String> {
        let k = match (op, self.nodes[a].ty) {
            (BinaryOp::Pow, Ty::F) => return Ok(self.pow(a, b)),
            (BinaryOp::Gt, _) => return self.binary(BinaryOp::Lt, b, a),
            (BinaryOp::Ge, _) => return self.binary(BinaryOp::Le, b, a),
            (BinaryOp::Add, Ty::F) => Bin::FAdd,
            (BinaryOp::Sub, Ty::F) => Bin::FSub,
            (BinaryOp::Mul, Ty::F) => Bin::FMul,
            (BinaryOp::Div, Ty::F) => Bin::FDiv,
            (BinaryOp::Max, Ty::F) => Bin::FMax,
            (BinaryOp::Min, Ty::F) => Bin::FMin,
            (BinaryOp::Eq, Ty::F) => Bin::FEq,
            (BinaryOp::Ne, Ty::F) => Bin::FNe,
            (BinaryOp::Lt, Ty::F) => Bin::FLt,
            (BinaryOp::Le, Ty::F) => Bin::FLe,
            (BinaryOp::Add, Ty::I) => Bin::IAdd,
            (BinaryOp::Sub, Ty::I) => Bin::ISub,
            (BinaryOp::Mul, Ty::I) => Bin::IMul,
            (BinaryOp::Max, Ty::I) => Bin::IMax,
            (BinaryOp::Min, Ty::I) => Bin::IMin,
            (BinaryOp::Eq, Ty::I) => Bin::IEq,
            (BinaryOp::Ne, Ty::I) => Bin::INe,
            (BinaryOp::Lt, Ty::I) => Bin::ILt,
            (BinaryOp::Le, Ty::I) => Bin::ILe,
            (op, ty) => return Err(format!("no code for {} of {ty:?}", op.name())),
        };
        Ok(self.bin(k, a, b))
    }

    /// Converts as `Op::Cast` does.
    pub fn cast(&mut self, v: Val, to: Ty) -> Val {
        let from = self.nodes[v].ty;
        match (from, to) {
            (Ty::F, Ty::I) => {
                let same = self.bin(Bin::FEq, v, v);
                let (t, zero) = (self.un(Un::Trunc, v), self.i(0));
                self.sel(same, t, zero)
            }
            (Ty::I, Ty::F) => self.un(Un::ToF, v),
            (Ty::B, Ty::F) => {
                let (a, b) = (self.f(1.0), self.f(0.0));
                self.sel(v, a, b)
            }
            (Ty::B, Ty::I) => {
                let (a, b) = (self.i(1), self.i(0));
                self.sel(v, a, b)
            }
            (Ty::F, Ty::B) => {
                let zero = self.f(0.0);
                self.bin(Bin::FNe, v, zero)
            }
            (Ty::I, Ty::B) => {
                let zero = self.i(0);
                self.bin(Bin::INe, v, zero)
            }
            _ => v,
        }
    }

    /// `frugl_ir::dropout::bits`.
    pub fn random(&mut self, seed: u32, run: Val, step: Val, element: Val) -> Val {
        let c = self.i(0x85EB_CA6Bu32 as i32);
        let k = self.bin(Bin::IMul, run, c);
        let seed = self.i(seed as i32);
        let mut k = self.bin(Bin::IXor, k, seed);
        let (mut x0, mut x1) = (element, step);
        let m = self.i(0xD256_D193u32 as i32);
        for _ in 0..10 {
            let high = self.bin(Bin::IMulhu, x0, m);
            let low = self.bin(Bin::IMul, x0, m);
            let mix = self.bin(Bin::IXor, high, k);
            x0 = self.bin(Bin::IXor, mix, x1);
            x1 = low;
            k = self.iaddc(k, 0x9E37_79B9u32 as i32);
        }
        self.un(Un::Shr(8), x0)
    }
}
