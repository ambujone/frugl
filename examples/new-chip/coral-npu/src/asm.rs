//! An encoder for RV32IMF, Zbb and the parts of RVV 1.0 that the backend uses.
//! Registers are plain numbers: `x`, `f` or `v` follows from the instruction.

pub type R = u32;

/// The vector state that `vsetvli` sets: the number of elements, the bits of
/// one and the registers in a group times 8.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Vtype {
    pub vl: usize,
    pub sew: usize,
    pub lmul8: usize,
}

impl Vtype {
    pub fn e32(vl: usize, lmul: usize) -> Vtype {
        Vtype {
            vl,
            sew: 32,
            lmul8: lmul * 8,
        }
    }
}

#[derive(Default)]
pub struct Asm {
    pub code: Vec<u32>,
    /// The vector state here, if it is known.
    pub vt: Option<Vtype>,
}

/// The form of the second operand of a vector instruction.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum V {
    /// A vector register.
    V(R),
    /// A scalar register, `x` or `f`.
    S(R),
}

/// Encodings of OP-V: `(funct6, funct3 with a vector, funct3 with a scalar)`.
pub type Vop = (u32, u32, u32);
const fn fp(f: u32) -> Vop {
    (f, 1, 5)
}
const fn int(f: u32) -> Vop {
    (f, 0, 4)
}
const fn mul(f: u32) -> Vop {
    (f, 2, 6)
}
pub const VFADD: Vop = fp(0b000000);
pub const VFREDUSUM: Vop = fp(0b000001);
pub const VFSUB: Vop = fp(0b000010);
pub const VFMIN: Vop = fp(0b000100);
pub const VFMAX: Vop = fp(0b000110);
pub const VFREDMAX: Vop = fp(0b000111);
pub const VFSGNJN: Vop = fp(0b001001);
pub const VFSGNJX: Vop = fp(0b001010);
pub const VMFEQ: Vop = fp(0b011000);
pub const VMFLE: Vop = fp(0b011001);
pub const VMFLT: Vop = fp(0b011011);
pub const VMFNE: Vop = fp(0b011100);
pub const VMFGT: Vop = fp(0b011101);
pub const VMFGE: Vop = fp(0b011111);
pub const VFDIV: Vop = fp(0b100000);
pub const VFRDIV: Vop = fp(0b100001);
pub const VFMUL: Vop = fp(0b100100);
pub const VFRSUB: Vop = fp(0b100111);
pub const VFMADD: Vop = fp(0b101000);
pub const VFNMSUB: Vop = fp(0b101011);
pub const VFMACC: Vop = fp(0b101100);
pub const VFNMSAC: Vop = fp(0b101111);
pub const VADD: Vop = int(0b000000);
pub const VSUB: Vop = int(0b000010);
pub const VRSUB: Vop = int(0b000011);
pub const VMIN: Vop = int(0b000101);
pub const VMAX: Vop = int(0b000111);
pub const VAND: Vop = int(0b001001);
pub const VXOR: Vop = int(0b001011);
pub const VMERGE: Vop = int(0b010111);
pub const VMSEQ: Vop = int(0b011000);
pub const VMSNE: Vop = int(0b011001);
pub const VMSLTU: Vop = int(0b011010);
pub const VMSLT: Vop = int(0b011011);
pub const VMSLE: Vop = int(0b011101);
pub const VMSGT: Vop = int(0b011111);
pub const VSLL: Vop = int(0b100101);
pub const VSRL: Vop = int(0b101000);
pub const VSRA: Vop = int(0b101001);
pub const VMUL: Vop = mul(0b100101);
pub const VMULHU: Vop = mul(0b100100);
pub const VMAND: Vop = mul(0b011001);
pub const VMNAND: Vop = mul(0b011101);
pub const VMOR: Vop = mul(0b011010);

impl Asm {
    pub fn w(&mut self, w: u32) {
        self.code.push(w);
    }

    fn i(&mut self, op: u32, f3: u32, rd: R, rs1: R, imm: i32) {
        assert!((-2048..2048).contains(&imm), "immediate {imm}");
        self.w((imm as u32) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op);
    }

    fn s(&mut self, op: u32, f3: u32, rs2: R, rs1: R, imm: i32) {
        assert!((-2048..2048).contains(&imm), "immediate {imm}");
        let u = imm as u32;
        self.w((u >> 5 & 0x7F) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | (u & 31) << 7 | op);
    }

    /// An instruction with three registers.
    pub fn r(&mut self, op: u32, f7: u32, f3: u32, rd: R, rs1: R, rs2: R) {
        self.w(f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op);
    }

    /// An integer instruction with two source registers.
    pub fn alu(&mut self, f7: u32, f3: u32, rd: R, rs1: R, rs2: R) {
        self.r(0x33, f7, f3, rd, rs1, rs2);
    }

    /// A float instruction. `f3` is the rounding mode where there is one.
    pub fn fpu(&mut self, f7: u32, f3: u32, rd: R, rs1: R, rs2: R) {
        self.r(0x53, f7, f3, rd, rs1, rs2);
    }

    /// `rd = rs1 * rs2 + rs3`, or `rs3 - rs1 * rs2` with `neg`.
    pub fn fma(&mut self, neg: bool, rd: R, rs1: R, rs2: R, rs3: R) {
        let op = if neg { 0x4B } else { 0x43 };
        self.w(rs3 << 27 | rs2 << 20 | rs1 << 15 | 7 << 12 | rd << 7 | op);
    }

    pub fn addi(&mut self, rd: R, rs1: R, imm: i32) {
        self.i(0x13, 0, rd, rs1, imm);
    }

    pub fn xori(&mut self, rd: R, rs1: R, imm: i32) {
        self.i(0x13, 4, rd, rs1, imm);
    }

    pub fn sltiu(&mut self, rd: R, rs1: R, imm: i32) {
        self.i(0x13, 3, rd, rs1, imm);
    }

    pub fn slli(&mut self, rd: R, rs1: R, n: u32) {
        self.i(0x13, 1, rd, rs1, n as i32);
    }

    pub fn srli(&mut self, rd: R, rs1: R, n: u32) {
        self.i(0x13, 5, rd, rs1, n as i32);
    }

    pub fn srai(&mut self, rd: R, rs1: R, n: u32) {
        self.i(0x13, 5, rd, rs1, n as i32 | 0x400);
    }

    pub fn add(&mut self, rd: R, rs1: R, rs2: R) {
        self.alu(0, 0, rd, rs1, rs2);
    }

    pub fn mul(&mut self, rd: R, rs1: R, rs2: R) {
        self.alu(1, 0, rd, rs1, rs2);
    }

    pub fn mv(&mut self, rd: R, rs: R) {
        self.addi(rd, rs, 0);
    }

    pub fn li(&mut self, rd: R, v: i32) {
        if (-2048..2048).contains(&v) {
            return self.addi(rd, 0, v);
        }
        let low = v << 20 >> 20;
        self.w((v.wrapping_sub(low) as u32) | rd << 7 | 0x37);
        if low != 0 {
            self.addi(rd, rd, low);
        }
    }

    /// `rd = rs + v`. It may use `tmp`.
    pub fn add_imm(&mut self, rd: R, rs: R, v: i64, tmp: R) {
        let v = v as i32;
        if (-2048..2048).contains(&v) {
            if v != 0 || rd != rs {
                self.addi(rd, rs, v);
            }
        } else if (-4096..4095).contains(&v) {
            self.addi(rd, rs, v / 2);
            self.addi(rd, rd, v - v / 2);
        } else {
            self.li(tmp, v);
            self.add(rd, rs, tmp);
        }
    }

    pub fn lw(&mut self, rd: R, rs1: R, off: i32) {
        self.i(0x03, 2, rd, rs1, off);
    }

    pub fn lbu(&mut self, rd: R, rs1: R, off: i32) {
        self.i(0x03, 4, rd, rs1, off);
    }

    pub fn flw(&mut self, rd: R, rs1: R, off: i32) {
        self.i(0x07, 2, rd, rs1, off);
    }

    pub fn sw(&mut self, rs2: R, rs1: R, off: i32) {
        self.s(0x23, 2, rs2, rs1, off);
    }

    pub fn sb(&mut self, rs2: R, rs1: R, off: i32) {
        self.s(0x23, 0, rs2, rs1, off);
    }

    pub fn fsw(&mut self, rs2: R, rs1: R, off: i32) {
        self.s(0x27, 2, rs2, rs1, off);
    }

    pub fn fmv(&mut self, rd: R, rs: R) {
        self.fpu(0x10, 0, rd, rs, rs);
    }

    /// The bits of an `x` register to an `f` register.
    pub fn fmv_w_x(&mut self, rd: R, rs: R) {
        self.fpu(0x78, 0, rd, rs, 0);
    }

    /// A branch over `skip` bytes. `f3` is 0 for equal, 1 for not equal and 6
    /// for less, unsigned.
    pub fn branch(&mut self, f3: u32, rs1: R, rs2: R, skip: i32) {
        assert!((-4096..4096).contains(&skip));
        let u = skip as u32;
        let high = (u >> 12 & 1) << 31 | (u >> 5 & 63) << 25;
        let low = (u >> 1 & 15) << 8 | (u >> 11 & 1) << 7;
        self.w(high | rs2 << 20 | rs1 << 15 | f3 << 12 | low | 0x63);
    }

    /// Goes to instruction `top` if `rs` is not 0.
    pub fn loop_back(&mut self, rs: R, top: usize) {
        let skip = (top as i64 - self.code.len() as i64) * 4;
        if skip >= -4096 {
            return self.branch(1, rs, 0, skip as i32);
        }
        self.branch(0, rs, 0, 8);
        let u = (skip - 4) as u32;
        let imm = (u >> 20 & 1) << 31 | (u >> 1 & 0x3FF) << 21 | (u >> 11 & 1) << 20;
        self.w(imm | (u >> 12 & 0xFF) << 12 | 0x6F);
    }

    /// Traps unless `idx`, as unsigned, is below `bound`.
    pub fn check(&mut self, idx: R, bound: R) {
        self.branch(6, idx, bound, 8);
        self.w(0x0010_0073);
    }

    /// Sets the vector state if it is another one. Elements past `vl` stay.
    pub fn vset(&mut self, t: Vtype, tmp: R) {
        if self.vt == Some(t) {
            return;
        }
        self.vt = Some(t);
        let lmul = match t.lmul8 {
            8 => 0,
            16 => 1,
            32 => 2,
            64 => 3,
            4 => 7,
            2 => 6,
            _ => unreachable!("LMUL {}/8", t.lmul8),
        };
        let sew = t.sew.trailing_zeros() - 3;
        let vtype = lmul | sew << 3;
        if t.vl < 32 {
            self.w(3 << 30 | vtype << 20 | (t.vl as u32) << 15 | 7 << 12 | 0x57);
        } else {
            self.li(tmp, t.vl as i32);
            self.w(vtype << 20 | tmp << 15 | 7 << 12 | 0x57);
        }
    }

    fn opv(&mut self, f6: u32, vm: u32, vs2: R, vs1: R, f3: u32, vd: R) {
        self.w(f6 << 26 | vm << 25 | vs2 << 20 | vs1 << 15 | f3 << 12 | vd << 7 | 0x57);
    }

    /// `vd = vs2 op b`, or for the products that add `vd = +-(b * vs2) + vd`
    /// and the like.
    pub fn v(&mut self, op: Vop, vd: R, vs2: R, b: V) {
        match b {
            V::V(r) => self.opv(op.0, 1, vs2, r, op.1, vd),
            V::S(r) => self.opv(op.0, 1, vs2, r, op.2, vd),
        }
    }

    /// An integer instruction with an immediate from -16 to 15, or a shift by
    /// up to 31.
    pub fn vi(&mut self, op: Vop, vd: R, vs2: R, imm: i32) {
        self.opv(op.0, 1, vs2, imm as u32 & 31, 3, vd);
    }

    /// `vd = v0 ? a : b`.
    pub fn vmerge(&mut self, float: bool, vd: R, b: R, a: V) {
        match a {
            V::V(a) => self.opv(VMERGE.0, 0, b, a, 0, vd),
            V::S(a) => self.opv(VMERGE.0, 0, b, a, if float { 5 } else { 4 }, vd),
        }
    }

    /// `vd = v0 ? 1 : b`.
    pub fn vmerge1(&mut self, vd: R, b: R) {
        self.opv(VMERGE.0, 0, b, 1, 3, vd);
    }

    /// A scalar in every element.
    pub fn splat(&mut self, float: bool, vd: R, s: R) {
        self.opv(VMERGE.0, 1, 0, s, if float { 5 } else { 4 }, vd);
    }

    pub fn vmv(&mut self, vd: R, vs: R) {
        self.opv(VMERGE.0, 1, 0, vs, 0, vd);
    }

    /// Copies one whole register, whatever the vector state is.
    pub fn vmv1r(&mut self, vd: R, vs: R) {
        self.opv(0b100111, 1, vs, 0, 3, vd);
    }

    /// `vfcvt`, `vfsqrt` and others that `kind` picks.
    pub fn vfunary(&mut self, f6: u32, kind: u32, vd: R, vs: R) {
        self.opv(f6, 1, vs, kind, 1, vd);
    }

    pub fn vfmv_f_s(&mut self, fd: R, vs: R) {
        self.opv(0b010000, 1, vs, 0, 1, fd);
    }

    /// Puts a 0 in the first element.
    pub fn vzero_s(&mut self, vd: R) {
        self.opv(0b010000, 1, 0, 0, 6, vd);
    }

    pub fn vid(&mut self, vd: R) {
        self.opv(0b010100, 1, 0, 17, 2, vd);
    }

    pub fn vcpop(&mut self, rd: R, vs: R) {
        self.opv(0b010000, 1, vs, 16, 2, rd);
    }

    pub fn vzext4(&mut self, vd: R, vs: R) {
        self.opv(0b010010, 1, vs, 4, 2, vd);
    }

    /// A load, or a store with `store`, of elements of `bytes` bytes, with
    /// the byte stride of a register if there is one.
    pub fn vmem(&mut self, store: bool, bytes: usize, v: R, rs1: R, stride: Option<R>) {
        let (mop, rs2) = stride.map_or((0, 0), |s| (2, s));
        let width = if bytes == 1 { 0 } else { 6 };
        let op = if store { 0x27 } else { 0x07 };
        self.w(mop << 26 | 1 << 25 | rs2 << 20 | rs1 << 15 | width << 12 | v << 7 | op);
    }

    /// Loads elements at the 32-bit byte offsets in `idx`.
    pub fn vluxei32(&mut self, vd: R, rs1: R, idx: R) {
        self.w(1 << 26 | 1 << 25 | idx << 20 | rs1 << 15 | 6 << 12 | vd << 7 | 0x07);
    }
}
