//! The rules of the scheduler.

use crate::term::Rules;
use crate::{B, How, Rule, larger, shapes};
use frugl_autodiff::{Optimizer, build_step};
use frugl_ir::{BinaryOp, DType, Graph, NodeId, Op, Persistent, ReduceOp, UnaryOp};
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
    for s in (0..4).flat_map(shapes) {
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
        }
    }
    rule.end();
}

/// A softmax and a cross entropy take the max, the sum and the values of a
/// row in one loop.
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
                graphs.push((b.g, 1));
            }
            for classes in BTreeSet::from([1, v.div_ceil(2), v]) {
                let mut b = b.clone();
                let t = b.input("t", DType::I32, rows);
                let d = b.input("d", DType::F32, rows);
                let y = b.op(Op::SoftmaxXent { classes }, &[x, t]);
                b.out(y);
                let y = b.op(Op::SoftmaxXentBwd { classes }, &[x, t, d]);
                b.out(y);
                graphs.push((b.g, classes as u64));
            }
            for (g, ints) in graphs {
                for t in TARGETS {
                    let how = How {
                        ints,
                        ..How::new(Rules::Bits)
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
    }
    rule.end();
}

/// Every `scatter_add` into a table of shape `s`, also into one that is there
/// already, with its number of rows.
fn scatters(s: &[usize]) -> Vec<(Graph, u64)> {
    let mut out = Vec::new();
    for axis in 0..s.len() {
        for at in [&[1][..], &[3], &[2, 2]] {
            for acc in [false, true] {
                let mut b = B::default();
                let from = [&s[..axis], at, &s[axis + 1..]].concat();
                let x = b.input("x", DType::F32, &from);
                let i = b.input("i", DType::I32, at);
                let mut args = vec![x, i];
                if acc {
                    args.push(b.param("w", s));
                }
                let y = b.to(Op::ScatterAdd { axis, acc }, &args, s);
                b.out(y);
                out.push((b.g, s[axis] as u64));
            }
        }
    }
    out
}

/// On a GPU a `scatter_add` goes through the places of the table.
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
            for reads in 0..16 {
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
    }
    rule.end();
}

/// A copy that a kernel made once is read twice.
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
    rule.end();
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
            // of them read again.
            for kind in 0..4 {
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
                let mut sum = b.op(Op::Binary(BinaryOp::Add), &[other, y]);
                if kind == 2 {
                    let [x, w] = operands(&mut b, &batch, mkn, (ta, tb));
                    let y = b.op(Op::MatMul { ta, tb }, &[x, w]);
                    sum = b.op(Op::Binary(BinaryOp::Add), &[y, sum]);
                }
                if kind == 3 {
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
#[test]
fn scale_by_matmul() {
    let mut rule = Rule::new("scale-by-matmul");
    let acts = |_: &Graph, p: &KernelProgram| any_gemm(p, |g| g.alpha != 1.0);
    let wrong = |p: &mut KernelProgram| other_gemm(p, |g| g.alpha *= 2.0);
    for s in shapes(4).chain(larger(4, 9)) {
        for (ta, tb) in FLAGS {
            // The constants: of the first operand, of the second, of the
            // product and of what the product is added to.
            for which in 1..16 {
                let mut b = B::default();
                let [x, w] = operands(&mut b, &[s[0]], [s[1], s[2], s[3]], (ta, tb));
                let scaled = |b: &mut B, x: NodeId, k: usize| {
                    if which >> k & 1 == 0 {
                        return x;
                    }
                    let c = b.konst([0.1, -3.0, 0.7][k], &b.shape(x));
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

/// On CUDA several matmuls of one value run as one.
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
    }
    rule.end();
}

/// On CUDA with f16 matmuls the operands are scaled to fit, and the products
/// back.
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
    rule.end();
}
