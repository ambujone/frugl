//! Which values are 0 whenever one input is.

use crate::{BinaryOp, Graph, Leaf, NodeId, Op, ReduceOp, UnaryOp};

/// Whether `node` is 0 for any params and other inputs whenever every
/// element of `leaf` is 0, so that it has no gradient either. It is found
/// from the ops alone, by the number that every element of a value then is.
/// A product has one if a factor is 0 and a sum if every term has one.
/// `false` where the ops do not show it, also if it is true.
pub fn zero_with(g: &Graph, leaf: Leaf, node: NodeId) -> bool {
    let mut known: Vec<Option<f64>> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let arg = |i: usize| known[n.args[i].index()];
        let zero = |i: usize| arg(i).filter(|v| *v == 0.0);
        known.push(match &n.op {
            op if op.leaf() == Some(leaf) => Some(0.0),
            Op::Const(v) => Some(*v),
            Op::Unary(op) => arg(0).map(|x| unary(*op, x)),
            Op::Binary(op) => match (op, arg(0), arg(1)) {
                (op, Some(a), Some(b)) => Some(binary(*op, a, b)),
                (BinaryOp::Mul, ..) => zero(0).or(zero(1)),
                (BinaryOp::Div, ..) => zero(0),
                _ => None,
            },
            Op::MatMul { .. } => zero(0).or(zero(1)),
            Op::Where => match arg(0) {
                Some(c) => arg(if c != 0.0 { 1 } else { 2 }),
                None => arg(1).filter(|a| Some(*a) == arg(2)),
            },
            Op::Concat { .. } => arg(0).filter(|a| (1..n.args.len()).all(|i| arg(i) == Some(*a))),
            Op::Reshape
            | Op::Permute(_)
            | Op::Broadcast
            | Op::Slice { .. }
            | Op::Gather { .. }
            | Op::Reduce {
                op: ReduceOp::Max, ..
            } => arg(0),
            // Every dtype has 0 and 1.
            Op::Cast => arg(0).filter(|v| *v == 0.0 || *v == 1.0),
            Op::Pad { .. } | Op::Reduce { .. } | Op::Dropout { .. } => zero(0),
            _ => None,
        });
    }
    known[node.index()] == Some(0.0)
}

fn unary(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
    }
}

fn binary(op: BinaryOp, a: f64, b: f64) -> f64 {
    let truth = |t: bool| if t { 1.0 } else { 0.0 };
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Pow => a.powf(b),
        BinaryOp::Eq => truth(a == b),
        BinaryOp::Ne => truth(a != b),
        BinaryOp::Lt => truth(a < b),
        BinaryOp::Le => truth(a <= b),
        BinaryOp::Gt => truth(a > b),
        BinaryOp::Ge => truth(a >= b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse;

    /// Whether the last line of `ops` is 0 with `adv`. `%w` is a param, `%m`
    /// another input, `%x` the product of `%w` and `%adv`, `%one` 1 and
    /// `%zero` 0.
    fn zero(ops: &str) -> bool {
        let last = ops.trim().lines().last().unwrap();
        let g = parse(&format!(
            "
param w: f32[2] = [1, 2]
input adv: f32[2]
input m: f32[2]
%w = param(w) : f32[2]
%adv = input(adv) : f32[2]
%m = input(m) : f32[2]
%x = mul(%w, %adv) : f32[2]
%one = const(1) : f32[2]
%zero = const(0) : f32[2]
{ops}
output out = {}
",
            last.trim().split(' ').next().unwrap()
        ))
        .unwrap_or_else(|e| panic!("{ops}: {e:?}"));
        zero_with(&g, g.lookup("adv").unwrap(), g.output("out").unwrap())
    }

    #[test]
    fn a_sum_is_zero_if_every_term_is() {
        for ops in [
            "%y = div(%x, %m) : f32[2]",
            "%y = add(%x, %x) : f32[2]",
            "%y = sub(%x, %adv) : f32[2]",
            "%y = max(%x, %zero) : f32[2]",
            "%y = reduce_sum(%x, axes=[0]) : f32[]",
            "%y = concat(%x, %adv, axis=0) : f32[4]",
            // A clipped advantage and its square.
            "%n = neg(%one) : f32[2]\n%h = min(%adv, %one) : f32[2]\n\
             %c = max(%h, %n) : f32[2]\n%y = mul(%w, %c) : f32[2]",
            "%two = const(2) : f32[2]\n%y = pow(%x, %two) : f32[2]",
            "%c = gt(%adv, %zero) : bool[2]\n%y = where(%c, %w, %zero) : f32[2]",
            "%c = eq(%adv, %zero) : bool[2]\n%y = where(%c, %zero, %w) : f32[2]",
            "%c = gt(%adv, %zero) : bool[2]\n%f = cast(%c) : f32[2]\n%y = mul(%w, %f) : f32[2]",
            "%c = gt(%w, %m) : bool[2]\n%y = where(%c, %x, %adv) : f32[2]",
        ] {
            assert!(zero(ops), "{ops}");
        }
    }

    #[test]
    fn a_part_of_its_own_is_not_zero() {
        for ops in [
            "%y = mul(%w, %w) : f32[2]",
            "%y = add(%x, %w) : f32[2]",
            "%y = sub(%x, %w) : f32[2]",
            "%y = sub(%w, %x) : f32[2]",
            "%y = max(%x, %w) : f32[2]",
            "%y = min(%w, %x) : f32[2]",
            "%y = div(%w, %x) : f32[2]",
            "%y = div(%adv, %adv) : f32[2]",
            "%y = exp(%x) : f32[2]",
            "%y = cos(%x) : f32[2]",
            "%y = pow(%x, %w) : f32[2]",
            "%y = concat(%x, %w, axis=0) : f32[4]",
            "%y = concat(%w, %x, axis=0) : f32[4]",
            "%c = gt(%w, %m) : bool[2]\n%y = where(%c, %x, %w) : f32[2]",
            "%c = gt(%w, %m) : bool[2]\n%y = where(%c, %w, %x) : f32[2]",
            "%c = le(%adv, %zero) : bool[2]\n%y = where(%c, %w, %zero) : f32[2]",
            // The sum of 1 and 1 is not 1 and 0.5 is 0 as an integer.
            "%s = reduce_sum(%one, axes=[0], keep) : f32[1]\n%b = broadcast(%s) : f32[2]\n\
             %y = sub(%b, %one) : f32[2]",
            "%half = const(0.5) : f32[2]\n%i = cast(%half) : i32[2]\n%f = cast(%i) : f32[2]\n\
             %c = eq(%f, %half) : bool[2]\n%y = where(%c, %zero, %w) : f32[2]",
        ] {
            assert!(!zero(ops), "{ops}");
        }
    }
}
