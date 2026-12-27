//! The rules of the gradients, over real numbers.

use crate::term::Rules;
use crate::{B, How, Rule, larger, shapes};
use frugl_ir::{BinaryOp, DType, Node, NodeId, Op};

fn how(ints: usize) -> How {
    How {
        ints: ints as u64,
        ..How::new(Rules::Real)
    }
}

fn any(_: &[Node]) -> bool {
    true
}

/// Moves the part that a slice or a pad of the backward pass reads.
fn other_part(nodes: &mut [Node]) -> bool {
    for n in nodes {
        if let Op::Slice { start, end } = &mut n.op
            && let Some(k) = start.iter().position(|&s| s > 0)
        {
            (start[k], end[k]) = (start[k] - 1, end[k] - 1);
            return true;
        }
    }
    false
}

/// Subtracts where the backward pass adds.
fn other_sum(nodes: &mut [Node]) -> bool {
    let add = nodes.iter_mut().find(|n| n.op == Op::Binary(BinaryOp::Add));
    add.map(|n| n.op = Op::Binary(BinaryOp::Sub)).is_some()
}

/// Every pad by 0 to 2 before and after each axis.
// Slow: runs each program on symbols, every small shape.
#[test]
fn d_pad() {
    let mut rule = Rule::new("d-pad");
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 9)))
    {
        for around in 0..9usize.pow(s.len() as u32) {
            let part = |k: usize| around / 9usize.pow(k as u32) % 9;
            let start: Vec<usize> = (0..s.len()).map(|k| part(k) / 3).collect();
            let wide: Vec<usize> = (0..s.len())
                .map(|k| s[k] + start[k] + part(k) % 3)
                .collect();
            let mut b = B::default();
            let x = b.param("x", &s);
            let y = b.to(Op::Pad { start }, &[x], &wide);
            rule.grads(&b, &[y], how(1), any, other_part);
        }
    }
    rule.end();
}

/// Two and three parts of 1 to 3 along each axis.
#[test]
fn d_concat() {
    let mut rule = Rule::new("d-concat");
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 9)))
    {
        for axis in 0..s.len() {
            for more in shapes(1).chain(shapes(2)) {
                let mut b = B::default();
                let mut args = vec![b.param("x", &s)];
                for (k, n) in more.into_iter().enumerate() {
                    let mut s = s.clone();
                    s[axis] = n;
                    args.push(b.input(&format!("x{k}"), DType::F32, &s));
                }
                let y = b.op(Op::Concat { axis }, &args);
                rule.grads(&b, &[y], how(1), any, other_part);
            }
            // The first or the second of three parts gets no gradient.
            for k in 0..2 {
                let mut b = B::default();
                let args = [0, 1, 2].map(|j| {
                    let mut s = s.clone();
                    s[axis] += j;
                    b.param(&format!("{}{j}", if j == k { "still" } else { "x" }), &s)
                });
                let y = b.op(Op::Concat { axis }, &args);
                rule.grads(&b, &[y], how(1), any, other_part);
            }
        }
    }
    rule.end();
}

/// The scan `solve` or not, both ways through time, by all its args.
fn scans(rule: &mut Rule, solve: bool) {
    let other_way = |nodes: &mut [Node]| {
        nodes.iter_mut().any(|n| match &mut n.op {
            Op::DecayMul { reverse } | Op::DecaySolve { reverse } => {
                *reverse = !*reverse;
                n.ty.shape[n.ty.shape.len() - 2] > 1
            }
            _ => false,
        })
    };
    for s in (3..5)
        .flat_map(shapes)
        .chain((3..5).flat_map(|r| larger(r, 9)))
    {
        let (s, k) = (&s[..s.len() - 1], s[s.len() - 1]);
        let time = &s[..s.len() - 1];
        for reverse in [false, true] {
            let mut b = B::default();
            let ab = [time, &[k]].concat();
            let args = [
                b.param("a", &ab),
                b.input("b", DType::F32, &ab),
                b.input("x", DType::F32, s),
                b.input("g", DType::F32, time),
            ];
            let op = match solve {
                true => Op::DecaySolve { reverse },
                false => Op::DecayMul { reverse },
            };
            let y = b.op(op, &args);
            rule.grads(&b, &[y], how(1), any, other_way);
        }
    }
}

#[test]
fn d_scan_decay() {
    let mut rule = Rule::new("d-scan-decay");
    scans(&mut rule, false);
    rule.end();
}

#[test]
fn d_solve() {
    let mut rule = Rule::new("d-solve");
    scans(&mut rule, true);
    rule.end();
}

/// Images and filters of up to 3 by 3 and random larger ones, with every
/// stride that fits.
#[test]
fn d_conv2d() {
    let mut rule = Rule::new("d-conv2d");
    // With a smaller stride a gradient reads other places.
    let wrong = |nodes: &mut [Node]| {
        (nodes.iter_mut()).any(|n| match &mut n.op {
            Op::Conv2dInputBwd { stride } | Op::Conv2dWeightBwd { stride } if *stride > 1 => {
                *stride -= 1;
                true
            }
            _ => false,
        })
    };
    for (n, o, c) in [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2)] {
        for s in shapes(4).chain(larger(4, 40)) {
            let &[h, w, kh, kw] = &s[..] else {
                unreachable!()
            };
            if kh > h || kw > w {
                continue;
            }
            for stride in 1..=3 {
                let mut b = B::default();
                let x = b.input("x", DType::F32, &[n, c, h, w]);
                let f = b.param("w", &[o, c, kh, kw]);
                let y = b.op(Op::Conv2d { stride }, &[x, f]);
                // The gradients are ops of their own, with their own.
                let dy = b.input("d", DType::F32, &b.shape(y));
                let dx = b.to(Op::Conv2dInputBwd { stride }, &[dy, f], &[n, c, h, w]);
                let dw = b.to(Op::Conv2dWeightBwd { stride }, &[dy, x], &[o, c, kh, kw]);
                rule.grads(&b, &[y], how(1), any, wrong);
                rule.grads(&b, &[y, dx, dw], how(1), any, other_sum);
            }
        }
    }
    rule.end();
}

/// A table that a gather and something else read, in this order or the other.
#[test]
fn d_gather_into() {
    let mut rule = Rule::new("d-gather-into");
    let acts =
        |nodes: &[Node]| (nodes.iter()).any(|n| matches!(n.op, Op::ScatterAdd { acc: true, .. }));
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 9)))
    {
        for axis in 0..s.len() {
            for at in [&[][..], &[1], &[3], &[2, 2]] {
                for order in 0..3 {
                    let mut b = B::default();
                    let w = b.param("w", &s);
                    let i = b.input("i", DType::I32, at);
                    let gather = |b: &mut B| b.op(Op::Gather { axis }, &[w, i]);
                    let square = |b: &mut B| b.op(Op::Binary(BinaryOp::Mul), &[w, w]);
                    let ys: Vec<NodeId> = match order {
                        0 => vec![gather(&mut b), square(&mut b)],
                        1 => vec![square(&mut b), gather(&mut b)],
                        _ => vec![gather(&mut b), square(&mut b), gather(&mut b)],
                    };
                    let wrong = |nodes: &mut [Node]| {
                        let into = nodes.iter_mut().find_map(|n| match &mut n.op {
                            Op::ScatterAdd { acc, .. } if *acc => Some((acc, &mut n.args)),
                            _ => None,
                        });
                        // The gradient that was there is lost.
                        into.map(|(acc, args)| (*acc = false, args.pop())).is_some()
                    };
                    rule.grads(&b, &ys, how(s[axis]), acts, wrong);
                }
            }
        }
    }
    rule.end();
}

/// Every value that two or more nodes read gets the sum of their gradients:
/// all graphs of up to four products and sums of two leaves.
#[test]
fn d_many_readers() {
    let mut rule = Rule::new("d-many-readers");
    let acts = |nodes: &[Node]| nodes.iter().any(|n| n.op == Op::Binary(BinaryOp::Add));
    // Each node is a sum or a product of two that are there.
    fn grow(b: &B, nodes: &[NodeId], more: usize, f: &mut impl FnMut(&B, NodeId)) {
        for (i, &x) in nodes.iter().enumerate() {
            for &y in &nodes[..=i] {
                for op in [BinaryOp::Add, BinaryOp::Mul] {
                    let mut b = b.clone();
                    let z = b.op(Op::Binary(op), &[x, y]);
                    f(&b, z);
                    if more > 1 {
                        grow(&b, &[nodes, &[z]].concat(), more - 1, f);
                    }
                }
            }
        }
    }
    let mut b = B::default();
    let leaves = [b.param("x", &[2]), b.input("z", DType::F32, &[2])];
    grow(&b, &leaves, 4, &mut |b, y| {
        rule.grads(b, &[y], how(1), acts, other_sum);
    });
    // Random larger ones.
    for seed in 0..60u64 {
        let mut b = b.clone();
        let mut nodes = leaves.to_vec();
        for k in 0..6 + seed % 7 {
            let pick = |of| crate::term::mix(seed * 40 + k, of) as usize;
            let args = [1, 2].map(|of| nodes[pick(of) % nodes.len()]);
            let op = [BinaryOp::Add, BinaryOp::Add, BinaryOp::Mul][pick(3) % 3];
            nodes.push(b.op(Op::Binary(op), &args));
        }
        rule.grads(&b, &nodes[nodes.len() - 1..], how(1), acts, other_sum);
    }
    // Two nodes read one param.
    let more = [&leaves[..], &[b.op(Op::Param(0), &[])]].concat();
    grow(&b, &more, 3, &mut |b, y| {
        rule.grads(b, &[y], how(1), acts, other_sum);
    });
    rule.end();
}
