//! C text of Kernel IR values: storage and register types, constants,
//! element addresses and instructions. Other backends whose kernel language
//! is C-like, such as Metal, reuse it with the names of `frugl_rt.h`.

use frugl_ir::{BinaryOp, DType, UnaryOp};
use frugl_sched::{Access, Inst, KernelProgram, Reg};

pub fn storage_ty(d: DType) -> &'static str {
    match d {
        DType::F32 => "float",
        DType::I32 => "int32_t",
        DType::Bool => "uint8_t",
        DType::BF16 | DType::F16 => "uint16_t",
        DType::I8 => "int8_t",
        DType::Q8 | DType::Q4 | DType::Ternary | DType::Fp4 => "uint8_t",
    }
}

pub fn reg_ty(d: DType) -> &'static str {
    match d {
        DType::F32 => "float",
        DType::I32 => "int32_t",
        DType::Bool => "int",
        _ => unreachable!("registers are f32, i32 or bool"),
    }
}

/// A C literal of `v` rounded to `d`, matching the interpreter, which first
/// rounds constants to f32. An i32 is exact: f32 does not hold every number
/// above 2^24.
pub fn literal(v: f64, d: DType) -> String {
    let f = v as f32;
    match d {
        DType::F32 if f.is_nan() => "NAN".into(),
        DType::F32 if f.is_infinite() => if f > 0.0 { "INFINITY" } else { "-INFINITY" }.into(),
        DType::F32 => format!("{f:?}f"),
        DType::I32 => match v as i32 {
            i32::MIN => "INT32_MIN".into(),
            i => i.to_string(),
        },
        DType::I8 => (f as i8).to_string(),
        DType::Bool => if f != 0.0 { "1" } else { "0" }.into(),
        // The bits of a bf16 value in memory, rounded as frugl_bf16_store
        // rounds.
        DType::BF16 => format!("0x{:04x}", bf16_bits(f)),
        // The same for f16. A table of a param's values needs constants, so
        // this cannot be a call of frugl_f16_store.
        DType::F16 => format!("0x{:04x}", f16_bits(f)),
        _ => unreachable!("the scheduler rejects {d} storage"),
    }
}

/// The bits of `x` rounded to bf16, to nearest even, as `frugl_rt.h`'s
/// `frugl_bf16_store` gives them.
fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// The bits of `x` rounded to f16, to nearest even, as `frugl_rt.h`'s
/// `frugl_f16_store` gives them.
fn f16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let (s, a) = ((u >> 16) as u16 & 0x8000, u & 0x7FFF_FFFF);
    if x.is_nan() {
        return s | 0x7E00 | ((a >> 13) & 0x3FF) as u16;
    }
    if a >= 0x477F_F000 {
        return s | 0x7C00;
    }
    if a >= 0x3880_0000 {
        let a = a - (112 << 23);
        return s | ((a + 0xFFF + ((a >> 13) & 1)) >> 13) as u16;
    }
    // Below 2^-14 an f16 is a whole number of 2^-24.
    s | (x.abs() * 2f32.powi(24)).round_ties_even() as u16
}

/// The lvalue of an access in loops indexed `i0`, `i1`, ..., with the
/// checked runtime index, if any, in the local named `index`.
pub fn element(a: &Access, index: Option<&str>) -> String {
    let mut terms = Vec::new();
    if a.offset != 0 {
        terms.push(a.offset.to_string());
    }
    terms.extend(strided(&a.strides));
    if let (Some(idx), Some(x)) = (&a.index, index) {
        match idx.stride {
            1 => terms.push(x.to_string()),
            s => terms.push(format!("{x} * {s}")),
        }
    }
    format!("{}[{}]", a.buf, sum(&terms))
}

/// The terms `i{k} * strides[k]` of the loop indices with a stride.
fn strided(strides: &[isize]) -> Vec<String> {
    let term = |(k, &s): (usize, &isize)| match s {
        0 => None,
        1 => Some(format!("i{k}")),
        _ => Some(format!("i{k} * {s}")),
    };
    strides.iter().enumerate().filter_map(term).collect()
}

fn sum(terms: &[String]) -> String {
    if terms.is_empty() {
        "0".into()
    } else {
        terms.join(" + ")
    }
}

/// The value `inst` gives register `r` of a loop kernel of `p` whose
/// registers have the dtypes `regs`. A load reads the element `at` gives
/// for its access.
pub fn inst(
    p: &KernelProgram,
    regs: &[DType],
    r: Reg,
    inst: &Inst,
    at: impl FnOnce(&Access) -> String,
) -> String {
    let rt = regs[r.index()];
    match inst {
        Inst::Load(a) => {
            let at = at(a);
            let b = p.buffer(a.buf);
            match b.dtype {
                DType::Bool => format!("(int){at}"),
                DType::BF16 => format!("frugl_bf16_load({at})"),
                DType::F16 => format!("frugl_f16_load({at})"),
                DType::I8 => format!("(float){at}"),
                d if d.is_quantized() => {
                    // A quantized element is found from its index in the
                    // buffer, which `at`, `ptr[index]`, gives.
                    let (ptr, index) = at.split_once('[').expect("an element is ptr[index]");
                    let index = index.strip_suffix(']').expect("an element is ptr[index]");
                    format!("frugl_{d}_load({ptr}, {}, {index})", d.code_bytes(b.elems))
                }
                _ => at,
            }
        }
        Inst::Const(v) => literal(*v, rt),
        Inst::Index(k) => format!("(int32_t)i{k}"),
        Inst::Unary(u, x) => unary(*u, *x),
        Inst::Binary(b, x, y) => binary(*b, regs[x.index()], *x, *y),
        Inst::Select(c, x, y) => format!("r{} ? r{} : r{}", c.0, x.0, y.0),
        Inst::Cast(x) => cast(regs[x.index()], rt, *x),
        Inst::Random {
            seed,
            run,
            step,
            strides,
        } => format!(
            "frugl_random({seed}u, r{}, r{}, (uint32_t)({}))",
            run.0,
            step.0,
            sum(&strided(strides))
        ),
    }
}

/// Register `r` converted for a store to a buffer of dtype `d`.
pub fn store(d: DType, r: Reg) -> String {
    match d {
        DType::Bool => format!("(uint8_t)r{}", r.0),
        DType::BF16 => format!("frugl_bf16_store(r{})", r.0),
        DType::F16 => format!("frugl_f16_store(r{})", r.0),
        DType::I8 => format!("frugl_i8_store(r{})", r.0),
        _ => format!("r{}", r.0),
    }
}

fn unary(u: UnaryOp, x: Reg) -> String {
    let x = format!("r{}", x.0);
    match u {
        UnaryOp::Neg => format!("-{x}"),
        UnaryOp::Abs => format!("fabsf({x})"),
        UnaryOp::Exp => format!("expf({x})"),
        UnaryOp::Log => format!("logf({x})"),
        UnaryOp::Sqrt => format!("sqrtf({x})"),
        UnaryOp::Rsqrt => format!("1.0f / sqrtf({x})"),
        UnaryOp::Recip => format!("1.0f / {x}"),
        UnaryOp::Tanh => format!("frugl_tanhf({x})"),
        UnaryOp::Sin => format!("sinf({x})"),
        UnaryOp::Cos => format!("cosf({x})"),
    }
}

fn binary(b: BinaryOp, d: DType, x: Reg, y: Reg) -> String {
    let (x, y) = (format!("r{}", x.0), format!("r{}", y.0));
    let infix = |op: &str| format!("{x} {op} {y}");
    // Signed overflow is undefined in C. The IR wraps i32 add, sub and mul.
    let wrap = |op: &str| format!("(int32_t)((uint32_t){x} {op} (uint32_t){y})");
    match b {
        BinaryOp::Add if d == DType::I32 => wrap("+"),
        BinaryOp::Add => infix("+"),
        BinaryOp::Sub if d == DType::I32 => wrap("-"),
        BinaryOp::Sub => infix("-"),
        BinaryOp::Mul if d == DType::I32 => wrap("*"),
        BinaryOp::Mul => infix("*"),
        BinaryOp::Div => infix("/"),
        BinaryOp::Max => format!("frugl_maxf({x}, {y})"),
        BinaryOp::Min => format!("frugl_minf({x}, {y})"),
        BinaryOp::Pow => format!("frugl_powf({x}, {y})"),
        BinaryOp::Eq => infix("=="),
        BinaryOp::Ne => infix("!="),
        BinaryOp::Lt => infix("<"),
        BinaryOp::Le => infix("<="),
        BinaryOp::Gt => infix(">"),
        BinaryOp::Ge => infix(">="),
    }
}

/// Conversion between compute types with the rules of `Op::Cast`.
fn cast(from: DType, to: DType, x: Reg) -> String {
    let x = format!("r{}", x.0);
    match (from, to) {
        (a, b) if a == b => x,
        (DType::F32, DType::I32) => format!("frugl_f2i({x})"),
        (DType::F32, DType::Bool) => format!("{x} != 0.0f"),
        (DType::I32, DType::Bool) => format!("{x} != 0"),
        (_, DType::F32) => format!("(float){x}"),
        (DType::Bool, DType::I32) => format!("(int32_t){x}"),
        _ => unreachable!("cast from {from} to {to}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bits of a narrow constant are those that the interpreter rounds
    /// to. `cargo test --release -p frugl-codegen-c every -- --ignored` runs it.
    #[test]
    #[ignore = "checks all 2^32 inputs"]
    fn every_narrow_constant_has_the_interpreters_bits() {
        let part = |t: u32| {
            for x in (0..1 << 30).map(|i| f32::from_bits(t << 30 | i)) {
                let same = |bits: u16, want: u16| bits == want || x.is_nan();
                assert!(same(bf16_bits(x), frugl_interp::to_bf16(x)), "{x:e}");
                assert!(same(f16_bits(x), frugl_interp::to_f16(x)), "{x:e}");
            }
        };
        std::thread::scope(|s| (0..4).for_each(|t| drop(s.spawn(move || part(t)))));
    }
}
