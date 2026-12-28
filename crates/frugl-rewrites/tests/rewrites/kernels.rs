//! The rules of the scheduler.

use crate::term::Rules;
use crate::{B, How, Rule, larger, shapes};
use frugl_autodiff::{Optimizer, build_step, vjp};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Leaf, NodeId, Op, ParamInfo, ParamSource, Persistent, ReduceOp,
    TensorType, UnaryOp,
};
use frugl_sched::{
    BufKind, Gemm, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Target, joined_gradients,
    schedule_for,
};
use std::collections::BTreeSet;
use std::sync::Arc;

const TARGETS: [Target; 4] = [Target::Cpu, Target::Gpu, Target::Cuda, Target::Chip];
const GPUS: [Target; 2] = [Target::Gpu, Target::Cuda];

fn nests(p: &mut KernelProgram) -> impl Iterator<Item = &mut LoopNest> {
    p.kernels
        .iter_mut()
        .filter_map(|k| match &mut Arc::make_mut(k).body {
            KernelBody::Loop(l) => Some(l),
            _ => None,
        })
}

/// Makes the first add a subtraction and any other op of two numbers an add.
fn other_op(p: &mut KernelProgram) -> bool {
    let insts = nests(p)
        .flat_map(|l| &mut l.passes)
        .flat_map(|p| &mut p.insts);
    for (_, i) in insts {
        if let Inst::Binary(b, ..) = i {
            *b = match b {
                BinaryOp::Add => BinaryOp::Sub,
                _ => BinaryOp::Add,
            };
            return true;
        }
    }
    false
}

/// Makes a load read one element along a loop on which it walked.
pub fn other_place(p: &mut KernelProgram) -> bool {
    for l in nests(p) {
        for pass in &mut l.passes {
            let sizes = [&l.outer[..], &pass.inner[..]].concat();
            for (_, i) in &mut pass.insts {
                if let Inst::Load(a) = i
                    && let Some(k) = (0..sizes.len()).find(|&k| sizes[k] > 1 && a.strides[k] != 0)
                {
                    a.strides[k] = 0;
                    return true;
                }
            }
        }
    }
    false
}

/// Every order of `n` axes.
fn orders(n: usize) -> Vec<Vec<usize>> {
    match n {
        0 => vec![vec![]],
        _ => (orders(n - 1).iter())
            .flat_map(|o| {
                (0..n).map(move |at| {
                    let mut o = o.clone();
                    o.insert(at, n - 1);
                    o
                })
            })
            .collect(),
    }
}

/// `x` through each view: as it is, permuted, repeated, as one axis, and
/// without its first row.
fn views(b: &B, x: NodeId) -> Vec<(B, NodeId)> {
    let s = b.shape(x);
    let mut out = vec![(b.clone(), x)];
    let mut add = |f: &dyn Fn(&mut B) -> NodeId| {
        let mut b = b.clone();
        let v = f(&mut b);
        out.push((b, v));
    };
    for o in orders(s.len()) {
        add(&|b| b.op(Op::Permute(o.clone()), &[x]));
    }
    add(&|b| b.to(Op::Broadcast, &[x], &[&[2], &s[..]].concat()));
    add(&|b| b.to(Op::Reshape, &[x], &[s.iter().product()]));
    if s.first().is_some_and(|&n| n > 1) {
        let mut start = vec![0; s.len()];
        start[0] = 1;
        add(&|b| {
            b.op(
                Op::Slice {
                    start: start.clone(),
                    end: s.clone(),
                },
                &[x],
            )
        });
    }
    out
}

/// A program for each op that can read `x` in its own loop.
fn readers(b: &B, x: NodeId) -> Vec<Graph> {
    let s = b.shape(x);
    let mut out = Vec::new();
    let mut add = |f: &dyn Fn(&mut B) -> NodeId| {
        let mut b = b.clone();
        let y = f(&mut b);
        b.out(y);
        out.push(b.g);
    };
    add(&|b| b.op(Op::Unary(UnaryOp::Exp), &[x]));
    add(&|b| {
        let y = b.input("z", DType::F32, &s);
        b.op(Op::Binary(BinaryOp::Sub), &[y, x])
    });
    for axes in (1..1 << s.len()).map(|m| (0..s.len()).filter(|a| m >> a & 1 == 1).collect()) {
        let axes: Vec<usize> = axes;
        for op in [ReduceOp::Sum, ReduceOp::Max] {
            let axes = axes.clone();
            let keep = false;
            add(&move |b| {
                b.op(
                    Op::Reduce {
                        op,
                        axes: axes.clone(),
                        keep,
                    },
                    &[x],
                )
            });
        }
    }
    for axis in 0..s.len() {
        add(&|b| {
            let y = b.input("z", DType::F32, &s);
            b.op(Op::Concat { axis }, &[y, x])
        });
        let mut start = vec![0; s.len()];
        start[axis] = 1;
        let mut wide = s.clone();
        wide[axis] += 2;
        add(&|b| {
            let y = b.to(
                Op::Pad {
                    start: start.clone(),
                },
                &[x],
                &wide,
            );
            b.op(Op::Unary(UnaryOp::Neg), &[y])
        });
    }
    if !s.is_empty() {
        add(&|b| b.op(Op::Softmax, &[x]));
    }
    if let [.., m, n] = s[..]
        && m == n
    {
        let fill = f64::NEG_INFINITY;
        add(&|b| b.op(Op::CausalMask { fill, window: None }, &[x]));
        add(&|b| {
            b.op(
                Op::CausalMask {
                    fill,
                    window: Some(2),
                },
                &[x],
            )
        });
    }
    add(&|b| {
        let [step, run] = [
            b.input("step", DType::F32, &[]),
            b.input("run", DType::F32, &[]),
        ];
        b.op(Op::Dropout { p: 0.25, seed: 3 }, &[x, step, run])
    });
    out
}

/// An op is computed in the loop of what reads it.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn fuse_elementwise() {
    // Its label names each op of a kernel.
    let fused = |_: &Graph, p: &KernelProgram| p.kernels.iter().any(|k| k.label.contains('+'));
    let mut rule = Rule::new("fuse-elementwise");
    let mut check = |g: &Graph| {
        for t in TARGETS {
            rule.kernels(g, t, How::new(Rules::Bits), fused, other_op);
        }
    };
    let mul = |s: &[usize]| {
        let mut b = B::default();
        let [x, y] = [b.param("x", s), b.input("y", DType::F32, s)];
        let v = b.op(Op::Binary(BinaryOp::Mul), &[x, y]);
        (b, v)
    };
    let all = (0..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 5)));
    for s in all {
        let (b, v) = mul(&s);
        for (b, v) in views(&b, v) {
            for g in readers(&b, v) {
                check(&g);
            }
        }
    }
    // And each other op, in one shape.
    let s = [2, 3];
    let mut ops = Vec::new();
    let new = || {
        let mut b = B::default();
        let [x, y] = [b.param("x", &s), b.input("y", DType::F32, &s)];
        (b, x, y)
    };
    for u in UnaryOp::ALL {
        let (mut b, x, _) = new();
        let v = b.op(Op::Unary(u), &[x]);
        ops.push((b, v));
    }
    for op in BinaryOp::ALL {
        let (mut b, x, y) = new();
        let mut v = b.op(Op::Binary(op), &[x, y]);
        if op.is_comparison() {
            v = b.op(Op::Where, &[v, x, y]);
        }
        ops.push((b, v));
    }
    for d in [DType::BF16, DType::F16, DType::I32, DType::Bool] {
        let (mut b, x, _) = new();
        let v = b.cast(x, d);
        let v = b.cast(v, DType::F32);
        ops.push((b, v));
    }
    for (b, v) in ops {
        for g in readers(&b, v) {
            check(&g);
        }
        // A value that something else needs too is stored.
        let mut kept = b.clone();
        kept.out(v);
        for g in readers(&kept, v) {
            check(&g);
        }
        for op in [BinaryOp::Mul, BinaryOp::Div] {
            let mut twice = b.clone();
            let y = twice.op(Op::Unary(UnaryOp::Exp), &[v]);
            let z = twice.op(Op::Binary(op), &[v, y]);
            twice.out(z);
            check(&twice.g);
            twice.out(y);
            check(&twice.g);
        }
    }
    rule.end();
}

/// Whether a loop does `f`.
fn any_loop(p: &KernelProgram, f: impl Fn(&LoopNest) -> bool) -> bool {
    (p.kernels.iter()).any(|k| matches!(&k.body, KernelBody::Loop(l) if f(l)))
}

fn any_gemm(p: &KernelProgram, f: impl Fn(&Gemm) -> bool) -> bool {
    (p.kernels.iter()).any(|k| matches!(&k.body, KernelBody::Gemm(g) if f(g)))
}

/// Changes the first GEMM.
fn other_gemm(p: &mut KernelProgram, f: impl Fn(&mut Gemm)) -> bool {
    let gemm = p
        .kernels
        .iter_mut()
        .find_map(|k| match &mut Arc::make_mut(k).body {
            KernelBody::Gemm(g) => Some(g),
            _ => None,
        });
    gemm.map(f).is_some()
}

/// Every way to write `n` as up to three factors.
fn factors(n: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![n]];
    for a in (1..=n).filter(|a| n.is_multiple_of(*a)) {
        out.push(vec![a, n / a]);
        for b in (1..=n / a).filter(|b| (n / a).is_multiple_of(*b)) {
            out.push(vec![a, b, n / a / b]);
        }
    }
    out
}

/// A reshape is only another way to walk the same elements.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn view_reshape() {
    let mut rule = Rule::new("view-reshape");
    let acts = |_: &Graph, p: &KernelProgram| p.kernels.len() == 1;
    for s in (0..4)
        .flat_map(shapes)
        .chain((2..4).flat_map(|r| larger(r, 6)))
    {
        let mut b = B::default();
        let x = b.param("x", &s);
        for (b, v) in views(&b, x) {
            for to in factors(b.shape(v).iter().product()) {
                let mut b = b.clone();
                let y = b.to(Op::Reshape, &[v], &to);
                let mut whole = b.clone();
                whole.out(y);
                rule.kernels(
                    &whole.g,
                    Target::Cpu,
                    How::new(Rules::Bits),
                    acts,
                    other_place,
                );
                let y = b.op(Op::Unary(UnaryOp::Neg), &[y]);
                b.out(y);
                for t in TARGETS {
                    rule.kernels(&b.g, t, How::new(Rules::Bits), acts, other_place);
                }
            }
        }
    }
    rule.end();
}

/// A view of a constant is that constant.
#[test]
fn view_of_a_constant() {
    let mut rule = Rule::new("view-of-a-constant");
    let constant = |_: &Graph, p: &KernelProgram| p.kernels.len() == 1;
    let other = |p: &mut KernelProgram| {
        let insts = nests(p)
            .flat_map(|l| &mut l.passes)
            .flat_map(|p| &mut p.insts);
        let mut consts = insts.filter_map(|(_, i)| match i {
            Inst::Const(c) => Some(c),
            _ => None,
        });
        consts.next().map(|c| *c += 1.0).is_some()
    };
    let large = (1..4).flat_map(|r| larger(r, 6));
    for s in (0..4).flat_map(shapes).chain(large) {
        let mut b = B::default();
        let c = b.konst(0.1, &s);
        for (b, v) in views(&b, c) {
            let s = b.shape(v);
            let mut b = b.clone();
            let x = b.param("x", &s);
            let y = b.op(Op::Binary(BinaryOp::Mul), &[x, v]);
            b.out(y);
            if s.len() == 2 {
                let w = b.param("w", &[s[1], 2]);
                let y = b.matmul(v, w);
                b.out(y);
            }
            for t in TARGETS {
                rule.kernels(&b.g, t, How::new(Rules::Bits), constant, other);
            }
            // Ops that read it at an index need it in memory.
            let Some((&n, rows)) = s.split_last() else {
                continue;
            };
            let mut graphs = Vec::new();
            {
                let mut b = b.clone();
                let i = b.input("i", DType::I32, &[2]);
                let axis = s.len() - 1;
                let y = b.op(Op::Gather { axis }, &[v, i]);
                b.out(y);
                graphs.push(b.g);
            }
            {
                let mut b = b.clone();
                let i = b.input("i", DType::I32, rows);
                let y = b.op(Op::SoftmaxXent { classes: n }, &[v, i]);
                b.out(y);
                graphs.push(b.g);
            }
            for g in graphs {
                for t in TARGETS {
                    let ints = n as u64;
                    let how = How {
                        ints,
                        ..How::new(Rules::Bits)
                    };
                    rule.kernels(&g, t, how, constant, other);
                }
            }
        }
    }
    rule.end();
}

/// A softmax and a cross entropy take the max, the sum and the values of a
/// row in one loop.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn softmax_keeps_exps() {
    let mut rule = Rule::new("softmax-keeps-exps");
    let acts = |_: &Graph, p: &KernelProgram| {
        any_loop(p, |l| {
            l.passes.iter().any(|p| p.reductions.iter().any(|r| r.wide))
        })
    };
    let wrong = |p: &mut KernelProgram| {
        let mut all = nests(p)
            .flat_map(|l| &mut l.passes)
            .flat_map(|p| &mut p.reductions);
        all.next().map(|r| r.op = ReduceOp::Sum).is_some()
    };
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 3)))
    {
        let mut b = B::default();
        let x = b.param("x", &s);
        for (b, x) in views(&b, x) {
            let s = b.shape(x);
            let (v, rows) = (s[s.len() - 1], &s[..s.len() - 1]);
            let mut graphs = Vec::new();
            {
                let mut b = b.clone();
                let y = b.op(Op::Softmax, &[x]);
                b.out(y);
                graphs.push((b.g, 1, false));
            }
            for classes in BTreeSet::from([1, v.div_ceil(2), v]) {
                let mut b = b.clone();
                let t = b.input("t", DType::I32, rows);
                let d = b.input("d", DType::F32, rows);
                let (mut loss, mut grad) = (b.clone(), b.clone());
                for (b, both) in [(&mut loss, false), (&mut b, true)] {
                    let y = b.op(Op::SoftmaxXent { classes }, &[x, t]);
                    b.out(y);
                    if both {
                        let y = b.op(Op::SoftmaxXentBwd { classes }, &[x, t, d]);
                        b.out(y);
                    }
                }
                let y = grad.op(Op::SoftmaxXentBwd { classes }, &[x, t, d]);
                grad.out(y);
                for (b, both) in [(loss, false), (grad, false), (b, true)] {
                    graphs.push((b.g, classes as u64, both));
                }
            }
            for (g, ints, both) in graphs {
                for t in TARGETS {
                    // With CUDA the gradient reads the maximum and the sum
                    // of its loss, as sums of one value. They make a plain
                    // zero of a minus zero.
                    let rules = match both && t.cuda() {
                        true => Rules::Real,
                        false => Rules::Bits,
                    };
                    let how = How {
                        ints,
                        ..How::new(rules)
                    };
                    rule.kernels(&g, t, how, acts, wrong);
                }
            }
        }
    }
    rule.end();
}

/// On a GPU what reads the gradient of a softmax or of a cross entropy
/// computes it.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn fuse_softmax_gradient() {
    let mut rule = Rule::new("fuse-softmax-gradient");
    let acts = |g: &Graph, p: &KernelProgram| {
        let bwd = |n: &NodeId| {
            matches!(
                g.nodes[n.index()].op,
                Op::SoftmaxBwd | Op::SoftmaxXentBwd { .. }
            )
        };
        (p.kernels.iter()).any(|k| k.nodes.len() > 1 && k.nodes.iter().any(bwd))
    };
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 4)))
    {
        let (v, rows) = (s[s.len() - 1], &s[..s.len() - 1]);
        for classes in 0..=v {
            let mut b = B::default();
            let [y, dy] = [b.param("y", &s), b.input("dy", DType::F32, &s)];
            let d = match classes {
                0 => b.op(Op::SoftmaxBwd, &[y, dy]),
                _ => {
                    let t = b.input("t", DType::I32, rows);
                    let d = b.input("d", DType::F32, rows);
                    b.op(Op::SoftmaxXentBwd { classes }, &[y, t, d])
                }
            };
            for g in readers(&b, d) {
                for t in GPUS {
                    let ints = classes.max(1) as u64;
                    let how = How {
                        ints,
                        ..How::new(Rules::Bits)
                    };
                    rule.kernels(&g, t, how, acts, other_op);
                }
            }
        }
        // One op reads the gradients of two softmaxes, which have a sum each.
        let mut b = B::default();
        let d = ["y", "z"].map(|y| {
            let y = [b.param(y, &s), b.input(&format!("d{y}"), DType::F32, &s)];
            b.op(Op::SoftmaxBwd, &y)
        });
        let y = b.op(Op::Binary(BinaryOp::Sub), &d);
        b.out(y);
        for t in GPUS {
            rule.kernels(&b.g, t, How::new(Rules::Bits), acts, other_op);
        }
    }
    rule.end();
}

/// Every `scatter_add` into a table of shape `s`, also into one that is there
/// already, with its number of rows. What it adds is an input, that without
/// its first row, or a permuted one. The table is a param or a value that the
/// step computes, which something else may read too.
fn scatters(s: &[usize]) -> Vec<(Graph, u64)> {
    let mut out = Vec::new();
    for axis in 0..s.len() {
        for at in [&[1][..], &[3], &[2, 2]] {
            for (from, table) in [
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 0),
                (1, 2),
                (2, 0),
                (2, 2),
            ] {
                let mut b = B::default();
                let shape = [&s[..axis], at, &s[axis + 1..]].concat();
                let x = match from {
                    0 => b.input("x", DType::F32, &shape),
                    1 => {
                        let mut end = shape.clone();
                        end[0] += 1;
                        let mut start = vec![0; end.len()];
                        start[0] = 1;
                        let x = b.input("x", DType::F32, &end);
                        b.op(Op::Slice { start, end }, &[x])
                    }
                    _ => {
                        let back: Vec<usize> = shape.iter().rev().copied().collect();
                        let x = b.input("x", DType::F32, &back);
                        b.op(Op::Permute((0..back.len()).rev().collect()), &[x])
                    }
                };
                let i = b.input("i", DType::I32, at);
                let mut args = vec![x, i];
                if table > 0 {
                    let mut w = b.param("w", s);
                    if table > 1 {
                        w = b.op(Op::Unary(UnaryOp::Exp), &[w]);
                    }
                    args.push(w);
                }
                let acc = table > 0;
                let y = b.to(Op::ScatterAdd { axis, acc }, &args, s);
                b.out(y);
                if table == 3 {
                    let y = b.op(Op::Unary(UnaryOp::Neg), &[args[2]]);
                    b.out(y);
                }
                out.push((b.g, s[axis] as u64));
            }
        }
    }
    out
}

/// On a GPU a `scatter_add` goes through the places of the table.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn scatter_by_place() {
    let mut rule = Rule::new("scatter-by-place");
    let acts = |_: &Graph, p: &KernelProgram| {
        any_loop(p, |l| {
            l.parallel
                && l.passes
                    .iter()
                    .any(|p| p.stores.iter().any(|s| s.accumulate))
        })
    };
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 9)))
    {
        for (g, ints) in scatters(&s) {
            for t in [Target::Cpu, Target::Gpu, Target::Chip] {
                let how = How {
                    ints,
                    ..How::new(Rules::Bits)
                };
                rule.kernels(&g, t, how, acts, other_place);
            }
        }
    }
    rule.end();
}

/// On CUDA a `scatter_add` is a matmul with a matrix of 0 and 1.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn scatter_by_matmul() {
    let mut rule = Rule::new("scatter-by-matmul");
    let acts = |_: &Graph, p: &KernelProgram| any_gemm(p, |_| true);
    let wrong = |p: &mut KernelProgram| other_gemm(p, |g| g.alpha = 2.0);
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 9)))
    {
        for (g, ints) in scatters(&s) {
            let how = How {
                ints,
                ..How::new(Rules::Real)
            };
            rule.kernels(&g, Target::Cuda, how, acts, wrong);
        }
    }
    rule.end();
}

/// On a GPU a scan runs one column of its state after another.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn scan_by_column() {
    let mut rule = Rule::new("scan-by-column");
    let acts = |_: &Graph, p: &KernelProgram| {
        // With one step there is no state to keep.
        any_loop(p, |l| {
            l.ordered > 0 && l.outer.last().is_some_and(|&t| t > 1)
        })
    };
    for s in (3..5)
        .flat_map(shapes)
        .chain((3..5).flat_map(|r| larger(r, 9)))
    {
        let (s, k) = (&s[..s.len() - 1], s[s.len() - 1]);
        let time = &s[..s.len() - 1];
        for (solve, reverse) in [(false, false), (false, true), (true, false), (true, true)] {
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
            b.out(y);
            for t in TARGETS {
                rule.kernels(&b.g, t, How::new(Rules::Bits), acts, other_op);
            }
        }
    }
    rule.end();
}

/// A put into the state that it updates stores only what changes.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn put_in_place() {
    let mut rule = Rule::new("put-in-place");
    let acts = |g: &Graph, p: &KernelProgram| {
        let put = |n: &NodeId| matches!(g.nodes[n.index()].op, Op::PutAlongAxis { .. });
        let state = |k: &Kernel| {
            k.writes()
                .iter()
                .any(|&b| p.buffer(b).kind == BufKind::State)
        };
        (p.kernels.iter()).any(|k| k.nodes.iter().any(put) && state(k))
    };
    for s in (1..4)
        .flat_map(shapes)
        .chain((1..4).flat_map(|r| larger(r, 4)))
    {
        for (axis, w) in (0..s.len()).flat_map(|a| [(a, 1), (a, 2)]) {
            // The last ones: an op reads the old value after the put, the
            // same node or one of its own.
            for reads in (0..16).chain([16, 24, 32, 40]) {
                let mut b = B::default();
                let a = b.state("a", &s);
                let from = [&s[..axis], &[w], &s[axis + 1..]].concat();
                let i = b.input("i", DType::I32, &from);
                let v = b.input("v", DType::F32, &from);
                // What else reads the old value and the new one.
                if reads & 1 > 0 {
                    let y = b.op(Op::Unary(UnaryOp::Neg), &[a]);
                    b.out(y);
                }
                let n = b.op(Op::PutAlongAxis { axis }, &[a, i, v]);
                if reads & 2 > 0 {
                    let y = b.op(Op::Unary(UnaryOp::Exp), &[n]);
                    b.out(y);
                }
                if reads & 4 > 0 {
                    b.state("b", &s);
                    b.g.add_update(Persistent::State(1), n);
                }
                if reads & 8 > 0 {
                    b.out(n);
                }
                b.g.add_update(Persistent::State(0), n);
                let old = match reads {
                    16.. if reads & 16 > 0 => Some(a),
                    16.. => Some(b.op(Op::State(0), &[])),
                    _ => None,
                };
                if let Some(old) = old {
                    let y = b.op(Op::Unary(UnaryOp::Neg), &[old]);
                    b.out(y);
                }
                // Two values for one place are an error of the program.
                let n: usize = s[axis + 1..].iter().product();
                let places = (0..from.iter().product()).map(|e: usize| (e / n % w + 1) % s[axis]);
                let known = match w {
                    1 => vec![],
                    _ if s[axis] == 1 => continue,
                    _ => vec![("i".into(), places.map(|p| p as f64).collect())],
                };
                for t in TARGETS {
                    let ints = s[axis] as u64;
                    let known = known.clone();
                    let how = How {
                        ints,
                        known,
                        ..How::new(Rules::Bits)
                    };
                    rule.kernels(&b.g, t, how, acts, other_place);
                }
            }
        }
        // A put into a value that the step computes, which something else may
        // read too.
        for (axis, again) in (0..s.len()).flat_map(|a| [(a, false), (a, true)]) {
            let mut b = B::default();
            let a = b.param("a", &s);
            let a = b.op(Op::Unary(UnaryOp::Exp), &[a]);
            let from = [&s[..axis], &[1], &s[axis + 1..]].concat();
            let i = b.input("i", DType::I32, &from);
            let v = b.input("v", DType::F32, &from);
            let n = b.op(Op::PutAlongAxis { axis }, &[a, i, v]);
            b.out(n);
            if again {
                let y = b.op(Op::Unary(UnaryOp::Neg), &[a]);
                b.out(y);
            }
            for t in TARGETS {
                let ints = s[axis] as u64;
                let how = How {
                    ints,
                    ..How::new(Rules::Bits)
                };
                rule.kernels(&b.g, t, how, acts, other_place);
            }
        }
    }
    rule.end();
}

/// The loops of a convolution and of its gradients.
#[test]
fn conv_by_matmul() {
    let mut rule = Rule::new("conv-by-matmul");
    let acts = |_: &Graph, p: &KernelProgram| any_loop(p, |_| true);
    let sizes = shapes(3).flat_map(|a| shapes(4).map(move |b| [&a[..], &b].concat()));
    for (at, s) in sizes.enumerate() {
        let &[n, o, c, h, w, kh, kw] = &s[..] else {
            unreachable!()
        };
        // Two of the images, filters and channels are enough.
        if kh > h || kw > w || n.max(o).max(c) > 2 {
            continue;
        }
        let stride = at % 2 + 1;
        let out = [n, o, (h - kh) / stride + 1, (w - kw) / stride + 1];
        let mut b = B::default();
        let x = b.input("x", DType::F32, &[n, c, h, w]);
        let f = b.param("w", &[o, c, kh, kw]);
        let dy = b.input("dy", DType::F32, &out);
        let y = b.op(Op::Conv2d { stride }, &[x, f]);
        b.out(y);
        let y = b.to(Op::Conv2dInputBwd { stride }, &[dy, f], &[n, c, h, w]);
        b.out(y);
        let y = b.to(Op::Conv2dWeightBwd { stride }, &[dy, x], &[o, c, kh, kw]);
        b.out(y);
        for t in [Target::Cpu, Target::Cuda, Target::Chip] {
            rule.kernels(&b.g, t, How::new(Rules::Bits), acts, other_op);
        }
        // Operands that are views: the images after the first one of more,
        // and filters whose rows and columns trade places.
        let mut b = B::default();
        let x = b.input("x", DType::F32, &[n + 1, c, h, w]);
        let (start, end) = (vec![1, 0, 0, 0], vec![n + 1, c, h, w]);
        let x = b.op(Op::Slice { start, end }, &[x]);
        let f = b.param("w", &[o, c, kw, kh]);
        let f = b.op(Op::Permute(vec![0, 1, 3, 2]), &[f]);
        let y = b.op(Op::Conv2d { stride }, &[x, f]);
        b.out(y);
        for t in [Target::Cpu, Target::Cuda, Target::Chip] {
            // The kernel of a CPU has no loop.
            let acts = |_: &Graph, _: &KernelProgram| true;
            rule.kernels(&b.g, t, How::new(Rules::Bits), acts, other_op);
        }
    }
    rule.end();
}

/// A copy that a kernel made once is read twice.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn one_copy_for_two() {
    let mut rule = Rule::new("one-copy-for-two");
    let acts = |g: &Graph, p: &KernelProgram| {
        schedule_for(g, Target::Cpu).unwrap().kernels.len() > p.kernels.len()
    };
    for s in (2..4)
        .flat_map(shapes)
        .chain((2..4).flat_map(|r| larger(r, 6)))
    {
        let mut b = B::default();
        let x = b.param("x", &s);
        let x = b.op(Op::Unary(UnaryOp::Exp), &[x]);
        for (b, v) in views(&b, x) {
            let s = b.shape(v);
            if s.len() < 2 {
                continue;
            }
            // Two matmuls, a reshape and an op that read the same view.
            for which in 1..16 {
                let mut b = b.clone();
                let n = s[s.len() - 1];
                for k in 0..2 {
                    if which >> k & 1 == 1 {
                        let w = b.param(&format!("w{k}"), &[n, 2]);
                        let y = b.matmul(v, w);
                        b.out(y);
                    }
                }
                if which & 4 > 0 {
                    let y = b.to(Op::Reshape, &[v], &[s.iter().product()]);
                    b.out(y);
                }
                if which & 8 > 0 {
                    let y = b.op(Op::Unary(UnaryOp::Neg), &[v]);
                    b.out(y);
                    b.out(v);
                }
                for t in GPUS {
                    rule.kernels(&b.g, t, How::new(Rules::Bits), acts, other_place);
                }
            }
        }
    }
    for s in shapes(3).chain(larger(3, 6)) {
        for g in copies(&s) {
            for t in GPUS {
                rule.kernels(&g, t, How::new(Rules::Bits), acts, other_place);
            }
        }
    }
    rule.end();
}

/// Two copies in different orders, of a value that one loop, two passes or a
/// loop over other axes made, and that something else may read as it is.
fn copies(s: &[usize]) -> Vec<Graph> {
    let mut out = Vec::new();
    let all = orders(s.len());
    for (k, made) in (0..all.len()).flat_map(|k| (0..3).map(move |m| (k, m))) {
        for reads in 1..6 {
            let mut b = B::default();
            let exp = |b: &mut B, name: &str, s: &[usize]| {
                let x = b.param(name, s);
                b.op(Op::Unary(UnaryOp::Exp), &[x])
            };
            let x = match made {
                0 => exp(&mut b, "x", s),
                1 => {
                    let parts = ["x", "y"].map(|name| {
                        let x = b.param(name, s);
                        let end = s.iter().enumerate();
                        let end = end.map(|(k, &n)| if k == 0 { n.div_ceil(2) } else { n });
                        let (start, end) = (vec![0; s.len()], end.collect());
                        b.op(Op::Slice { start, end }, &[x])
                    });
                    b.op(Op::Concat { axis: 0 }, &parts)
                }
                _ => {
                    let x = exp(&mut b, "x", &[s.iter().product()]);
                    b.to(Op::Reshape, &[x], s)
                }
            };
            if reads == 5 {
                let y = b.op(Op::Unary(UnaryOp::Neg), &[x]);
                b.out(y);
            }
            let read = |b: &mut B, order: &[usize], name: &str| {
                let v = b.op(Op::Permute(order.to_vec()), &[x]);
                let n = *b.shape(v).last().unwrap();
                let w = b.param(name, &[n, 2]);
                let y = b.matmul(v, w);
                b.out(y);
            };
            read(&mut b, &all[k], "w0");
            if (2..5).contains(&reads) {
                read(&mut b, &all[(k + reads - 1) % all.len()], "w1");
            }
            out.push(b.g);
        }
    }
    out
}

/// Both ways to store each operand of a matmul.
const FLAGS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// Two operands of a matmul of `[m, k]` and `[k, n]` as `flags` store them,
/// the first one of `batch` matrices.
fn operands(b: &mut B, batch: &[usize], [m, k, n]: [usize; 3], flags: (bool, bool)) -> [NodeId; 2] {
    let shape = |t: bool, r: usize, c: usize| if t { [c, r] } else { [r, c] };
    let id = b.g.params.len();
    let x = [batch, &shape(flags.0, m, k)].concat();
    [
        b.input(&format!("a{id}"), DType::F32, &x),
        b.param(&format!("b{id}"), &shape(flags.1, k, n)),
    ]
}

/// On CUDA a GEMM adds its products to the sum that is there.
#[test]
fn add_by_matmul() {
    let mut rule = Rule::new("add-by-matmul");
    let acts = |_: &Graph, p: &KernelProgram| any_gemm(p, |g| g.beta == 1.0);
    let wrong = |p: &mut KernelProgram| other_gemm(p, |g| g.alpha = 2.0);
    for s in shapes(4).chain(larger(4, 9)) {
        let (batch, mkn) = ([s[0]], [s[1], s[2], s[3]]);
        for (ta, tb) in FLAGS {
            // The other operand: a value, a product, and two products and one
            // of them read again. The last two add half of a product, which
            // something else may read before it is halved.
            for kind in 0..6 {
                let mut b = B::default();
                let [x, w] = operands(&mut b, &batch, mkn, (ta, tb));
                let y = b.op(Op::MatMul { ta, tb }, &[x, w]);
                let other = match kind {
                    0 => {
                        let z = b.param("z", &[s[0], s[1], s[3]]);
                        b.op(Op::Unary(UnaryOp::Exp), &[z])
                    }
                    _ => {
                        let [x, w] = operands(&mut b, &batch, mkn, (tb, ta));
                        b.op(Op::MatMul { ta: tb, tb: ta }, &[x, w])
                    }
                };
                let mut half = y;
                if kind > 3 {
                    let c = b.konst(0.5, &b.shape(y));
                    half = b.op(Op::Binary(BinaryOp::Mul), &[y, c]);
                }
                let mut sum = b.op(Op::Binary(BinaryOp::Add), &[other, half]);
                if kind == 2 {
                    let [x, w] = operands(&mut b, &batch, mkn, (ta, tb));
                    let y = b.op(Op::MatMul { ta, tb }, &[x, w]);
                    sum = b.op(Op::Binary(BinaryOp::Add), &[y, sum]);
                }
                if kind == 3 || kind == 5 {
                    b.out(y);
                }
                b.out(sum);
                rule.kernels(&b.g, Target::Cuda, How::new(Rules::Real), acts, wrong);
            }
        }
    }
    rule.end();
}

/// On CUDA a GEMM multiplies by the constant of an operand.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn scale_by_matmul() {
    let mut rule = Rule::new("scale-by-matmul");
    let acts = |_: &Graph, p: &KernelProgram| any_gemm(p, |g| g.alpha != 1.0);
    let wrong = |p: &mut KernelProgram| other_gemm(p, |g| g.alpha *= 2.0);
    for s in shapes(4).chain(larger(4, 9)) {
        for (ta, tb) in FLAGS {
            // The constants, which f32 holds: of the first operand, of the
            // second, of the product and of what the product is added to.
            for which in 1..16 {
                let mut b = B::default();
                let [x, w] = operands(&mut b, &[s[0]], [s[1], s[2], s[3]], (ta, tb));
                let scaled = |b: &mut B, x: NodeId, k: usize| {
                    if which >> k & 1 == 0 {
                        return x;
                    }
                    let c = b.konst([0.5, -3.0, 0.75][k], &b.shape(x));
                    b.op(Op::Binary(BinaryOp::Mul), &[c, x])
                };
                let (x, w) = (scaled(&mut b, x, 0), scaled(&mut b, w, 1));
                let y = b.op(Op::MatMul { ta, tb }, &[x, w]);
                let mut y = scaled(&mut b, y, 2);
                if which & 8 > 0 {
                    let z = b.param("z", &[s[0], s[1], s[3]]);
                    let z = b.op(Op::Unary(UnaryOp::Exp), &[z]);
                    y = b.op(Op::Binary(BinaryOp::Add), &[z, y]);
                }
                b.out(y);
                rule.kernels(&b.g, Target::Cuda, How::new(Rules::Real), acts, wrong);
            }
        }
        // A scaled operand behind a view, and what else reads it: nothing, an
        // op before the view and one after it.
        for reads in 0..3 {
            let mut b = B::default();
            let x = b.input("x", DType::F32, &[s[2], s[0], s[1]]);
            let c = b.konst(0.5, &b.shape(x));
            let x = b.op(Op::Binary(BinaryOp::Mul), &[x, c]);
            let v = b.op(Op::Permute(vec![1, 2, 0]), &[x]);
            let w = b.param("w", &[s[2], s[3]]);
            let y = b.matmul(v, w);
            b.out(y);
            if reads > 0 {
                let y = b.op(Op::Unary(UnaryOp::Neg), &[[x, v][reads - 1]]);
                b.out(y);
            }
            rule.kernels(&b.g, Target::Cuda, How::new(Rules::Real), acts, wrong);
        }
    }
    rule.end();
}

/// A step that trains `n` pairs of small matrices next to frozen ones that
/// all read the same value, as LoRA does, and what `scale` multiplies.
fn lora(n: usize, [t, c, r]: [usize; 3], scale: bool) -> Graph {
    let mut b = B::default();
    let x = b.input("x", DType::F32, &[2, t, c]);
    let x = b.op(Op::Unary(UnaryOp::Tanh), &[x]);
    let mut out = Vec::new();
    for i in 0..n {
        let w = b.param(&format!("w{i}"), &[c, c]);
        let down = b.param(&format!("a{i}"), &[r, c]);
        let up = b.param(&format!("b{i}"), &[c, r]);
        let y = b.matmul(x, w);
        let (ta, tb) = (false, true);
        let z = b.op(Op::MatMul { ta, tb }, &[x, down]);
        let mut z = b.op(Op::MatMul { ta, tb }, &[z, up]);
        if scale {
            let k = b.konst(0.5, &b.shape(z));
            z = b.op(Op::Binary(BinaryOp::Mul), &[z, k]);
        }
        out.push(b.op(Op::Binary(BinaryOp::Add), &[y, z]));
    }
    let y = (out[1..].iter()).fold(out[0], |y, &z| b.op(Op::Binary(BinaryOp::Mul), &[y, z]));
    let loss = b.loss(y);
    b.g.add_output("loss", loss);
    build_step(&b.g, "loss", Optimizer::Sgd).unwrap().graph
}

/// The products `x @ a.T`, `dy.T @ x` and `dy @ a` of `n` pairs of a value and
/// matrices of `r` rows and one more for every second one, with what `kind`
/// says about the order and the readers.
fn adapters(n: usize, [t, c, r]: [usize; 3], kind: usize) -> Graph {
    let mut b = B::default();
    let x = b.param("x", &[t, c]);
    let x = b.op(Op::Unary(UnaryOp::Tanh), &[x]);
    let rows = |i: usize| r + i % 2;
    let a: Vec<NodeId> = (0..n)
        .map(|i| b.param(&format!("a{i}"), &[rows(i), c]))
        .collect();
    for &a in &a {
        let y = b.op(
            Op::MatMul {
                ta: false,
                tb: true,
            },
            &[x, a],
        );
        b.out(y);
    }
    let mut parts = Vec::new();
    // A backward pass goes through them from the last.
    let order: Vec<usize> = if kind == 0 {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    for (at, &i) in order.iter().enumerate() {
        let g = b.input(&format!("g{i}"), DType::F32, &[t, 2]);
        let u = b.param(&format!("u{i}"), &[2, rows(i)]);
        let dy = b.matmul(g, u);
        let da = b.op(
            Op::MatMul {
                ta: true,
                tb: false,
            },
            &[dy, x],
        );
        // The new value of a matrix, whose gradient something reads early.
        b.g.add_update(Persistent::Param(i as u32 + 1), da);
        if kind == 2 && at == 0 {
            let y = b.op(Op::Unary(UnaryOp::Neg), &[da]);
            b.out(y);
        }
        if kind == 3 && at == 0 {
            // Another product of one gradient.
            let da = b.op(
                Op::MatMul {
                    ta: true,
                    tb: false,
                },
                &[dy, x],
            );
            b.out(da);
        }
        parts.push(b.matmul(dy, a[i]));
    }
    if kind == 4 {
        parts.iter().for_each(|&p| b.out(p));
        return b.g;
    }
    let mut sum = parts[0];
    for (k, &p) in parts[1..].iter().enumerate() {
        sum = b.op(Op::Binary(BinaryOp::Add), &[sum, p]);
        if kind == 5 && k + 2 < n {
            b.out(sum);
        }
    }
    if kind == 6 {
        b.out(parts[0]);
    }
    b.out(sum);
    b.g
}

/// On CUDA several matmuls of one value run as one.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn join_matmuls() {
    let mut rule = Rule::new("join-matmuls");
    let acts = |g: &Graph, _: &KernelProgram| joined_gradients(g).iter().any(|j| !j.is_empty());
    let wrong = |p: &mut KernelProgram| other_gemm(p, |g| g.alpha *= 2.0);
    // Together the small matrices have at most as many rows as columns.
    for s in shapes(3).chain(larger(3, 6)) {
        for (n, scale) in [(2, false), (2, true), (3, true)] {
            let g = lora(n, [s[0], n * s[2] + s[1] - 1, s[2]], scale);
            rule.kernels(&g, Target::Cuda, How::new(Rules::Real), acts, wrong);
        }
        for (n, kind) in [2, 3].into_iter().flat_map(|n| (0..7).map(move |k| (n, k))) {
            let g = adapters(n, [s[0], n * s[2] + n / 2 + s[1] - 1, s[2]], kind);
            rule.kernels(&g, Target::Cuda, How::new(Rules::Real), acts, wrong);
        }
    }
    rule.end();
}

/// On CUDA with f16 matmuls the operands are scaled to fit, and the products
/// back.
// Slow: runs each program on symbols, every small shape and target.
#[test]
fn f16_operands() {
    let mut rule = Rule::new("f16-operands");
    let acts = |_: &Graph, p: &KernelProgram| any_gemm(p, |g| g.factors.is_some());
    let wrong = |p: &mut KernelProgram| {
        for k in &mut p.kernels {
            if let KernelBody::Gemm(g) = &mut Arc::make_mut(k).body {
                g.factors = None;
            }
        }
        true
    };
    // A GEMM of at most 8 rows keeps its f32.
    let sizes = shapes(3).flat_map(|s| [(s.clone(), 0), (s, 8)]);
    for (s, more) in sizes.chain(larger(3, 6).map(|s| (s, 8))) {
        for (n, scale) in [(1, false), (2, true)] {
            let g = lora(n, [s[0] + 4, s[1] + more, s[2]], scale);
            let target = Target::CudaF16 { least: 1 };
            rule.kernels(&g, target, How::new(Rules::Real), acts, wrong);
        }
    }
    for s in shapes(2) {
        for g in halves(s[0] + 8, s[1]) {
            let target = Target::CudaF16 { least: 1 };
            rule.kernels(&g, target, How::new(Rules::Real), acts, wrong);
        }
        // Without f16 for all, the weights in bf16 share it.
        let g = frozen(s[0] + 8, s[1]);
        rule.kernels(&g, Target::Cuda, How::new(Rules::Real), acts, wrong);
    }
    rule.end();
}

/// On CUDA a copy of weights in f16 holds them with their LoRA update added, and
/// the two GEMMs of the update go away.
// Slow: runs each program on symbols, every small shape.
#[test]
fn lora_in_a_copy() {
    let mut rule = Rule::new("lora-in-a-copy");
    let change = |p: &mut KernelProgram| _ = frugl_sched::unpack(p, 1 << 20, 64);
    // Only the kernel of a copy with an update has a pass that sums.
    let sums = |k: &Arc<Kernel>| matches!(&k.body, KernelBody::Loop(l) if l.passes.len() == 2);
    let acts = move |_: &Graph, p: &KernelProgram| p.refresh.iter().any(sums);
    let wrong = |p: &mut KernelProgram| {
        let mut found = false;
        for k in &mut p.refresh {
            if let KernelBody::Loop(l) = &mut Arc::make_mut(k).body {
                for inst in l.passes.iter_mut().flat_map(|p| &mut p.insts) {
                    if let Inst::Const(scale) = &mut inst.1 {
                        (*scale, found) = (*scale * 2.0, true);
                    }
                }
            }
        }
        found
    };
    for s in shapes(4).chain(larger(4, 6)) {
        for (ta, tb) in FLAGS {
            for (down, up) in FLAGS {
                for kind in 0..5 {
                    // A GEMM of at most 8 rows unpacks what it reads.
                    let g = adapted([s[0] + 8, s[1], s[2], s[3]], [ta, tb, down, up], kind);
                    rule.changed(&g, Target::Cuda, How::new(Rules::Real), change, acts, wrong);
                }
            }
        }
    }
    rule.end();
}

/// `m` rows times the second matrix of weights in bf16 plus a LoRA update of
/// rank `r`, with what is transposed. By `kind` the update comes first, the same
/// weights and update multiply a second value, another update does, or
/// something else reads what the update multiplies by its second matrix.
fn adapted([m, k, n, r]: [usize; 4], [ta, tb, td, tu]: [bool; 4], kind: usize) -> Graph {
    let mut b = B::default();
    let stored = |t: bool, [i, j]: [usize; 2]| if t { [j, i] } else { [i, j] };
    let [rows, cols] = stored(tb, [k, n]);
    let ty = TensorType::new(DType::BF16, [2, rows, cols]);
    let w = b.g.add_param("w", ty, Init::Zeros);
    let w = b.op(Op::Param(w), &[]);
    let w = b.cast(w, DType::F32);
    let second = |b: &mut B, x: NodeId| {
        let s = b.shape(x);
        let (start, end) = (vec![1, 0, 0], s.clone());
        let x = b.op(Op::Slice { start, end }, &[x]);
        b.to(Op::Reshape, &[x], &s[1..])
    };
    let w = second(&mut b, w);
    for i in 0..if kind == 2 || kind == 3 { 2 } else { 1 } {
        let x = b.input(&format!("x{i}"), DType::F32, &stored(ta, [m, k]));
        let x = b.op(Op::Unary(UnaryOp::Tanh), &[x]);
        // With kind 2 both values are multiplied by the matrices of the first.
        let mut lora = |name: &str, t: bool, s: [usize; 2]| {
            let [rows, cols] = stored(t, s);
            let name = format!("{name}{}", if kind == 3 { i } else { 0 });
            let known = b.g.params.iter().position(|p| p.name == name);
            let a = match known {
                Some(p) => b.op(Op::Param(p as u32), &[]),
                None => b.param(&name, &[2, rows, cols]),
            };
            second(&mut b, a)
        };
        let (a, u) = (lora("a", td, [k, r]), lora("b", tu, [r, n]));
        let whole = |b: &mut B| b.op(Op::MatMul { ta, tb }, &[x, w]);
        let first = (kind != 1).then(|| whole(&mut b));
        let t = b.op(Op::MatMul { ta, tb: td }, &[x, a]);
        let z = b.op(Op::MatMul { ta: false, tb: tu }, &[t, u]);
        let c = b.konst(0.5, &[m, n]);
        let z = b.op(Op::Binary(BinaryOp::Mul), &[z, c]);
        let y = first.unwrap_or_else(|| whole(&mut b));
        let y = b.op(Op::Binary(BinaryOp::Add), &[y, z]);
        b.out(y);
        if kind == 4 {
            b.out(t);
        }
    }
    b.g
}

/// Matmuls of `t` rows by the second matrix of a param. A step writes that
/// matrix or all of them, and computes the new values after the matmuls or
/// between two of them.
fn halves(t: usize, c: usize) -> Vec<Graph> {
    let mut out = Vec::new();
    for (early, whole) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut b = B::default();
        let w = b.param("w", &[2, c, c]);
        b.g.params.push(ParamInfo {
            name: "w.1".into(),
            ty: TensorType::new(DType::F32, [c, c]),
            source: ParamSource::Slice {
                parent: 0,
                index: 1,
            },
            exact: false,
        });
        let row = 1;
        let one = b.op(Op::Param(row), &[]);
        let x = b.input("x", DType::F32, &[t, c]);
        let x = b.op(Op::Unary(UnaryOp::Tanh), &[x]);
        let (old, target) = if whole { (w, 0) } else { (one, row) };
        let new = |b: &mut B| b.op(Op::Unary(UnaryOp::Sin), &[old]);
        let y = b.matmul(x, one);
        b.out(y);
        let new = new(&mut b);
        b.g.add_update(Persistent::Param(target), new);
        if early {
            let x = b.op(Op::Unary(UnaryOp::Exp), &[y]);
            let y = b.matmul(x, one);
            b.out(y);
        }
        out.push(b.g);
    }
    out
}

/// A step that trains LoRA matrices next to frozen weights in bf16.
fn frozen(t: usize, c: usize) -> Graph {
    let mut b = B::default();
    let x = b.input("x", DType::F32, &[t, c]);
    let x = b.op(Op::Unary(UnaryOp::Tanh), &[x]);
    let ty = TensorType::new(DType::BF16, [c, c]);
    let w = b.g.add_param("w", ty, Init::Zeros);
    let w = b.op(Op::Param(w), &[]);
    let w = b.cast(w, DType::F32);
    let y = b.matmul(x, w);
    let [down, up] = [b.param("a", &[c, 1]), b.param("b", &[1, c])];
    let z = b.matmul(x, down);
    let z = b.matmul(z, up);
    let y = b.op(Op::Binary(BinaryOp::Add), &[y, z]);
    b.out(y);
    let dy = b.input("dy", DType::F32, &[t, c]);
    let grads = vjp(&mut b.g, y, dy, &[Leaf::Param(1), Leaf::Param(2)]).unwrap();
    for (p, d) in [1, 2].into_iter().zip(grads) {
        b.g.add_update(Persistent::Param(p), d.unwrap());
    }
    b.g
}
