//! Compile-time numbers: constants, shape dims, loop bounds and literals
//! before they meet a tensor.

use crate::ast::BinOp;
use frugl_ir::{DType, UnaryOp, math};
use std::fmt;

#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Num {
    Int(i64),
    Float(f64),
}

impl Num {
    /// The value if it is an integer of at least 1.
    pub fn positive_int(self) -> Option<u64> {
        match self {
            Num::Int(v) if v >= 1 => Some(v as u64),
            _ => None,
        }
    }

    pub fn to_f64(self) -> f64 {
        match self {
            Num::Int(v) => v as f64,
            Num::Float(v) => v,
        }
    }
}

impl fmt::Display for Num {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Num::Int(v) => write!(f, "{v}"),
            Num::Float(v) => write!(f, "{v:?}"),
        }
    }
}

/// The names of the elementwise math builtins.
pub const MATH: [&str; 9] = [
    "exp", "log", "sqrt", "rsqrt", "recip", "tanh", "abs", "sin", "cos",
];

/// Elementwise math builtins, which apply to numbers and float tensors.
pub fn math_fn(name: &str) -> Option<UnaryOp> {
    Some(match name {
        "exp" => UnaryOp::Exp,
        "log" => UnaryOp::Log,
        "sqrt" => UnaryOp::Sqrt,
        "rsqrt" => UnaryOp::Rsqrt,
        "recip" => UnaryOp::Recip,
        "tanh" => UnaryOp::Tanh,
        "abs" => UnaryOp::Abs,
        "sin" => UnaryOp::Sin,
        "cos" => UnaryOp::Cos,
        _ => return None,
    })
}

pub fn fold_unary(op: UnaryOp, x: Num) -> Num {
    let v = x.to_f64();
    match (op, x) {
        (UnaryOp::Neg, Num::Int(i)) if i != i64::MIN => Num::Int(-i),
        (UnaryOp::Abs, Num::Int(i)) if i != i64::MIN => Num::Int(i.abs()),
        _ => Num::Float(match op {
            UnaryOp::Neg => -v,
            UnaryOp::Abs => v.abs(),
            UnaryOp::Exp => math::exp(v),
            UnaryOp::Log => math::ln(v),
            UnaryOp::Sqrt => v.sqrt(),
            UnaryOp::Rsqrt => 1.0 / v.sqrt(),
            UnaryOp::Recip => 1.0 / v,
            UnaryOp::Tanh => math::tanh(v),
            UnaryOp::Sin => math::sin(v),
            UnaryOp::Cos => math::cos(v),
        }),
    }
}

/// `x` converted to `dtype`, with the value that the cast gives a tensor:
/// all arithmetic is in f32, so only an integer that stays one is not an f32
/// on the way.
pub fn cast(x: Num, dtype: DType) -> Num {
    let v = dtype.round(match x {
        Num::Int(v) if !dtype.is_float() => v as f64,
        _ => DType::F32.round(x.to_f64()),
    });
    match dtype.is_float() {
        true => Num::Float(v),
        false => Num::Int(v as i64),
    }
}

/// Folds `a op b`. Integer arithmetic stays integral and must be exact:
/// `/` with a remainder is an error. Mixing in a float gives a float. `%`
/// takes integers and its result has the sign of `b`, as in Python, so
/// `l % 4` is 0 to 3 for any `l`.
/// `lhs` and `rhs` are the operands' source text, used in messages.
pub fn fold_binary(op: BinOp, a: Num, b: Num, lhs: &str, rhs: &str) -> Result<Num, String> {
    use Num::{Float, Int};
    let overflow = || format!("`{lhs} {} {rhs}` overflows", op.symbol());
    Ok(match (a, b) {
        (Int(x), Int(y)) => match op {
            BinOp::Add => Int(x.checked_add(y).ok_or_else(overflow)?),
            BinOp::Sub => Int(x.checked_sub(y).ok_or_else(overflow)?),
            BinOp::Mul => Int(x.checked_mul(y).ok_or_else(overflow)?),
            BinOp::Div if y == 0 => return Err(format!("`{lhs} / {rhs}` divides by zero")),
            BinOp::Rem if y == 0 => return Err(format!("`{lhs} % {rhs}` divides by zero")),
            BinOp::Rem => {
                let r = x.checked_rem(y).ok_or_else(overflow)?;
                // The sign of the divisor, as in Python: `-1 % 4` is 3.
                Int(if r != 0 && (r < 0) != (y < 0) {
                    r + y
                } else {
                    r
                })
            }
            // The least integer over -1 overflows.
            BinOp::Div => match (x.checked_rem(y), x.checked_div(y)) {
                (Some(0), Some(q)) => Int(q),
                (Some(_), _) => {
                    return Err(format!(
                        "`{lhs} / {rhs}` is not exact: {x} is not a multiple of {y}, pick numbers \
                         that divide, or write `floor({lhs} / {rhs})` to round down"
                    ));
                }
                (None, _) => return Err(overflow()),
            },
            BinOp::Pow if y >= 0 => Int(u32::try_from(y)
                .ok()
                .and_then(|y| x.checked_pow(y))
                .ok_or_else(overflow)?),
            BinOp::Pow => Float(math::pow(x as f64, y as f64)),
            _ => return Err(not_numeric(op)),
        },
        _ if op == BinOp::Rem => {
            return Err(format!("`{lhs} % {rhs}` needs integers, got {a} and {b}"));
        }
        _ => {
            let (x, y) = (a.to_f64(), b.to_f64());
            Float(match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => x / y,
                BinOp::Pow => math::pow(x, y),
                _ => return Err(not_numeric(op)),
            })
        }
    })
}

fn not_numeric(op: BinOp) -> String {
    format!("`{}` needs tensor operands", op.symbol())
}
