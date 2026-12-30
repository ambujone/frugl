//! The matmuls of attention in f16, for the LoRA step of
//! [`Target::Cuda`](crate::Target::Cuda).
//!
//! A LoRA step multiplies by its frozen weights in f16, on the tensor cores
//! of the GPU. The matmuls of its attention multiply two values of the step
//! for each head, and both were in f32, which those cores do not multiply.
//! [`halve_heads`] stores these values in f16 too.
//!
//! - The queries, the keys, the values and all gradients are stored times a
//!   scale, as in [`half`](crate::half), so none is too large or too small.
//! - A softmax is stored as it is and only so. The backward pass then keeps half
//!   the bytes.
//!
//! The matmuls that change depend on the values they multiply and not on the
//! kernels around them, so a plan that computes a value again gets the same
//! bits. The sums of the matmuls stay in f32, also one that a matmul goes on
//! with.

use crate::half::{GEMV_ROWS, copy, copy_scaled, factors, new_reg, temp};
use crate::parts::PART;
use crate::schedule::{Scaled, is_view, scales};
use crate::shared::{by_frozen, root, stores_once};
use crate::{BufferId, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Reduction, Reg};
use frugl_ir::{BinaryOp, DType, Graph, Node, NodeId, Op, Phase, ReduceOp};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The products of a matmul over all its batches from which on it reads f16.
/// It is half of [`F16_PRODUCTS`](crate::F16_PRODUCTS), since two or three
/// matmuls read most of these values and each is rounded once.
const PRODUCTS: usize = 1 << 26;

/// The two values that matmul `n` multiplies.
fn factors_of(n: &Node) -> &[NodeId] {
    &n.args[..2]
}

/// The matmuls of a step in f16.
pub(crate) struct Heads {
    /// Whether each node is one.
    matmul: Vec<bool>,
    /// The numbers of the values that they multiply.
    read: HashSet<usize>,
}

impl Heads {
    /// Those of `g`, a LoRA step, where `number` gives the same number to a
    /// node and a copy that computes its value again.
    pub fn of(g: &Graph, number: &[usize]) -> Heads {
        let (mut matmul, scales) = candidates(g);
        let value = |a: &NodeId| number[source(g, &scales, *a)];
        let mut grad: HashMap<usize, bool> = HashMap::new();
        let mut softmax = vec![false; g.nodes.len()];
        for (n, &x) in g.nodes.iter().zip(number) {
            let backward = n.origin.phase == Phase::Backward;
            *grad.entry(x).or_insert(true) &= backward;
            softmax[x] |= n.op == Op::Softmax;
        }
        let kept = (g.outputs.iter().map(|o| o.node)).chain(g.updates.iter().map(|u| u.value));
        let kept: Vec<usize> = kept.map(|n| value(&n)).collect();
        loop {
            // Whether each value of the forward pass has to stay in f32. The
            // kernel of the gradient of a softmax reads it in f16.
            let mut wide = vec![false; g.nodes.len()];
            kept.iter().for_each(|&x| wide[x] = true);
            let reads =
                |i: &usize| !matmul[*i] && !is_view(&g.nodes[*i].op) && scales[*i].is_none();
            for n in (0..g.nodes.len()).filter(reads).map(|i| &g.nodes[i]) {
                for x in n.args.iter().map(value) {
                    wide[x] |= !softmax[x] || n.op != Op::SoftmaxBwd;
                }
            }
            for (n, _) in g.nodes.iter().zip(&matmul).filter(|(_, m)| **m) {
                n.args[2..].iter().for_each(|sum| wide[value(sum)] = true);
            }
            let fits = |a: &NodeId| match grad[&value(a)] {
                // The parts of a larger one would each have a scale.
                true => g.ty(*a).bytes() <= PART,
                false => !wide[value(a)] || rounded(g, &g.nodes[source(g, &scales, *a)]),
            };
            let next =
                (g.nodes.iter().zip(&matmul)).map(|(n, m)| *m && factors_of(n).iter().all(fits));
            let next: Vec<bool> = next.collect();
            if next == matmul {
                break;
            }
            matmul = next;
        }
        let read = (g.nodes.iter().zip(&matmul)).filter(|(_, m)| **m);
        let read = read
            .flat_map(|(n, _)| factors_of(n).iter().map(value))
            .collect();
        Heads { matmul, read }
    }

    /// Whether they multiply the value with number `x`.
    pub fn multiply(&self, x: usize) -> bool {
        self.read.contains(&x)
    }
}

/// Whether each node of `g` is a matmul that may read f16, which only a LoRA
/// step has, and what [`scales`] finds.
fn candidates(g: &Graph) -> (Vec<bool>, Vec<Option<Scaled>>) {
    let lora = by_frozen(g).next().is_some();
    let scales = match lora {
        true => scales(g),
        false => vec![None; g.nodes.len()],
    };
    // What is computed from a softmax one element at a time, such as its
    // dropout. An f16 copy of it takes as much memory as that of the softmax
    // saves.
    let mut soft = vec![false; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        soft[i] = matches!(n.op, Op::Dropout { .. } | Op::Binary(_) | Op::Where)
            && (n.args.iter().map(|a| root(g, *a)))
                .any(|a| soft[a] || g.nodes[a].op == Op::Softmax);
    }
    let large = |n: &Node| {
        lora && large(g, &scales, n) && !factors_of(n).iter().any(|a| soft[source(g, &scales, *a)])
    };
    (g.nodes.iter().map(large).collect(), scales)
}

/// The nodes whose values the matmuls of [`Heads`] may multiply, in this step
/// or in one that computes some of them again.
pub(crate) fn operands(g: &Graph) -> Vec<usize> {
    let (matmul, scales) = candidates(g);
    let matmuls = (g.nodes.iter().zip(matmul)).filter(|(_, m)| *m);
    let args = matmuls.flat_map(|(n, _)| factors_of(n));
    args.map(|a| source(g, &scales, *a)).collect()
}

/// The node of the value that a GEMM multiplies for a matmul of `a`: `a` is a
/// view of it, maybe times a constant.
fn source(g: &Graph, scales: &[Option<Scaled>], a: NodeId) -> usize {
    let mut i = root(g, a);
    while let Some((of, _)) = scales[i] {
        i = root(g, of);
    }
    i
}

/// True if `n` is a value that the step computes and rounds to f16 for all its
/// readers.
fn rounded(g: &Graph, n: &Node) -> bool {
    let from = |n: &Node, d: DType| n.op == Op::Cast && g.ty(n.args[0]).dtype == d;
    from(n, DType::F16) && from(g.node(n.args[0]), DType::F32)
}

/// True if `n` is a matmul of a batch of matrices by as many others, with
/// enough products. No operand is a leaf or rows that a GEMM may pick from a
/// table.
fn large(g: &Graph, scales: &[Option<Scaled>], n: &Node) -> bool {
    let batches = |a: &NodeId| {
        let shape = &g.ty(*a).shape;
        shape[..shape.len() - 2].iter().product::<usize>()
    };
    let (Op::MatMul { ta, .. } | Op::MatMulAdd { ta, .. }) = n.op else {
        return false;
    };
    let shape = &g.ty(n.args[0]).shape;
    let k = shape[shape.len() - if ta { 2 } else { 1 }];
    let made = |a: &NodeId| {
        let of = &g.nodes[source(g, scales, *a)];
        let picked = matches!(of.op, Op::Cast | Op::Gather { .. }) && !rounded(g, of);
        of.ty.dtype == DType::F32 && of.op.leaf().is_none() && !picked
    };
    n.ty.shape[n.ty.rank() - 2] > GEMV_ROWS
        && n.ty.elems().saturating_mul(k) >= PRODUCTS
        && factors_of(n).iter().all(|a| batches(a) > 1 && made(a))
}

/// Stores what the matmuls `heads` of `p` multiply in f16 and lets their GEMMs
/// read it. `p` is the program of `g`, whose values have the numbers `number`.
pub(crate) fn halve_heads(p: &mut KernelProgram, g: &Graph, number: &[usize], heads: &Heads) {
    // The buffers of softmaxes. One that is computed again may have no GEMM. It
    // is stored in the same way, so its gradient has the same bits.
    let mut softmaxes: Vec<BufferId> = Vec::new();
    let mut gemms: Vec<usize> = Vec::new();
    for (i, k) in p.kernels.iter().enumerate() {
        let KernelBody::Gemm(m) = &k.body else {
            let made = k
                .nodes
                .iter()
                .find(|n| g.node(**n).op == Op::Softmax && heads.multiply(number[n.index()]));
            if let Some(n) = made {
                let elems = g.ty(*n).elems();
                softmaxes.extend(
                    k.writes()
                        .into_iter()
                        .filter(|b| p.buffer(*b).elems == elems),
                );
            }
            continue;
        };
        if !k.nodes.iter().any(|n| heads.matmul[n.index()]) {
            continue;
        }
        let plain = m.pick.is_none() && m.factors.is_none() && m.limits().next().is_none();
        debug_assert!(plain, "kernel {i} is no matmul of two values");
        if plain {
            gemms.push(i);
        }
    }
    // The kernels that read and write each buffer. A GEMM gets other operands
    // only after [`store`] looked at those that it has.
    let mut uses = vec![[Vec::new(), Vec::new()]; p.buffers.len()];
    for (i, k) in p.kernels.iter().enumerate() {
        k.reads().iter().for_each(|b| uses[b.index()][0].push(i));
        k.writes().iter().for_each(|b| uses[b.index()][1].push(i));
    }
    let mut before: Vec<Vec<Kernel>> = vec![Vec::new(); p.kernels.len() + 1];
    // The f16 value of each buffer, its scale and the kernel from which on the
    // scale is known.
    let mut made: HashMap<BufferId, (BufferId, Option<BufferId>, usize)> = HashMap::new();
    let mut known: Vec<([Option<BufferId>; 2], [f32; 2], BufferId)> = Vec::new();
    for &i in &gemms {
        let KernelBody::Gemm(m) = &p.kernels[i].body else {
            unreachable!("kernel {i} is a GEMM")
        };
        let (operands, by) = ([m.a.buf, m.b.buf], [m.alpha, m.beta]);
        let halves = operands.map(|b| {
            if let Some(&half) = made.get(&b) {
                return half;
            }
            let half = store(
                p,
                b,
                softmaxes.contains(&b),
                &gemms,
                &uses[b.index()],
                &mut before,
            );
            made.insert(b, half);
            half
        });
        let scales = halves.map(|h| h.1);
        let f = match known.iter().find(|k| (k.0, k.1) == (scales, by)) {
            Some(k) => k.2,
            None => {
                let at = halves[0].2.max(halves[1].2);
                let origin = p.kernels[i].origin.clone();
                let name = format!("factors of {}", p.buffer(halves[0].0).name);
                let (f, store) = factors(p, name, (scales, by), &origin);
                before[at].push(store);
                known.push((scales, by, f));
                f
            }
        };
        if let KernelBody::Gemm(m) = &mut p.kernel_mut(i).body {
            for (o, half) in [&mut m.a, &mut m.b].into_iter().zip(halves) {
                (o.buf, o.dtype) = (half.0, DType::F16);
            }
            m.factors = Some(f);
        }
    }
    for &b in &softmaxes {
        if !made.contains_key(&b) {
            store(p, b, true, &gemms, &uses[b.index()], &mut before);
        }
    }
    let kernels = std::mem::take(&mut p.kernels);
    for (k, before) in kernels.into_iter().zip(before) {
        p.kernels.extend(before.into_iter().map(Arc::new));
        p.kernels.push(k);
    }
    // What the kernels of these gradients read. Few GEMMs make any of it, and
    // [`waits`] looks at all later kernels for each.
    let grads = (p.kernels.iter()).filter(|k| k.nodes.iter().any(|n| is_grad(g, *n)));
    let read: HashSet<BufferId> = grads.flat_map(|k| k.reads()).collect();
    let made = |k: &Kernel| matches!(&k.body, KernelBody::Gemm(m) if read.contains(&m.c.buf));
    for k in (0..p.kernels.len()).rev() {
        if made(&p.kernels[k])
            && let Some(next) = waits(p, g, k, &softmaxes)
        {
            p.kernels[k..next].rotate_left(1);
        }
    }
}

/// Whether node `n` computes the gradient of a softmax.
fn is_grad(g: &Graph, n: NodeId) -> bool {
    g.node(n).op == Op::SoftmaxBwd
}

/// The kernel that GEMM `k` can run right before, if that computes the gradient
/// of one of `softmaxes` from what the GEMM makes and nothing else reads that.
/// A softmax in f16 does not take over the memory of its scores, so while a
/// step computes one again, this gradient should not be there yet.
fn waits(p: &KernelProgram, g: &Graph, k: usize, softmaxes: &[BufferId]) -> Option<usize> {
    let KernelBody::Gemm(m) = &p.kernels[k].body else {
        return None;
    };
    let (c, uses) = (m.c.buf, p.kernels[k].reads());
    let mut readers = (k + 1..p.kernels.len()).filter(|&i| p.kernels[i].reads_from(c));
    let next = readers.next()?;
    let of = &p.kernels[next];
    let grad = of.nodes.iter().any(|&n| {
        let made = |x: &NodeId| x.index() == root(g, g.node(n).args[1]);
        is_grad(g, n) && p.kernels[k].nodes.iter().any(made)
    });
    let grad = grad && of.reads().iter().any(|b| softmaxes.contains(b));
    let still = (p.kernels[k + 1..next].iter().flat_map(|of| of.writes()))
        .all(|b| b != c && !uses.contains(&b));
    (grad && still && readers.next().is_none() && !uses.contains(&c)).then_some(next)
}

/// Stores `b` in f16, times a scale unless it is a softmax, and returns the
/// buffer, the buffer of the scale and the kernel from which on that is known.
/// `gemms` read values in f16, and `readers` and `writers` are the kernels that
/// read and write `b`. The kernels to run before each other one go to `before`.
/// Those that read a whole value run as soon as it is there, since the kernels
/// of an attention that runs in parts have none between them.
fn store(
    p: &mut KernelProgram,
    b: BufferId,
    softmax: bool,
    gemms: &[usize],
    [readers, writers]: &[Vec<usize>; 2],
    before: &mut [Vec<Kernel>],
) -> (BufferId, Option<BufferId>, usize) {
    // The step itself rounds some values.
    if p.buffer(b).dtype == DType::F16 {
        return (b, None, 0);
    }
    let last = *writers.last().expect("a kernel makes the value");
    if let [w] = writers[..] {
        divide_at_once(p, w, b);
    }
    let maker = match writers[..] {
        [w] if stores_once(p, w, b) => Some(w),
        _ => None,
    };
    let origin = p.kernels[last].origin.clone();
    // Only the GEMMs read a value times its scale. The kernel of the gradient of
    // a softmax reads that in f16 too.
    let only = readers
        .iter()
        .all(|k| gemms.contains(k) || softmax && matches!(p.kernels[*k].body, KernelBody::Loop(_)));
    let maker_only = maker.filter(|_| only && p.outputs.iter().all(|(_, o)| *o != b));
    if softmax && maker_only.is_some() {
        p.buffers[b.index()].dtype = DType::F16;
        weigh(p, b, readers);
        return (b, None, 0);
    }
    if let Some(w) = maker_only.filter(|_| !softmax) {
        let from = p.kernels[w].reads();
        if let Some((scale, find)) = copy_scaled(p, w, b, &origin) {
            let makes = |k: &usize| p.kernels[*k].writes().iter().any(|b| from.contains(b));
            let at = (0..w).rev().find(makes).map_or(w, |k| k + 1);
            before[at].extend(find);
            return (b, Some(scale), at);
        }
    }
    let name = format!("{} in f16", p.buffer(b).name);
    let half = temp(p, name, DType::F16, p.buffer(b).elems, &origin);
    let (scale, kernels) = copy(p, b, half, (!softmax).then_some(maker), &origin);
    before[last + 1].extend(kernels);
    (half, scale, last + 1)
}

/// Divides what the gradient of the softmax `b` subtracts, the sum of a row
/// times `b`, by the sum of the row of `b`. In f16 that is not quite 1. Where a
/// softmax is sure of one element, what is left there is as small as the
/// difference.
fn weigh(p: &mut KernelProgram, b: BufferId, readers: &[usize]) {
    for &k in readers {
        let KernelBody::Loop(l) = &mut p.kernel_mut(k).body else {
            continue;
        };
        for at in 0..l.passes.len() {
            let pass = &l.passes[at];
            let of = |r: Reg| pass.insts.iter().find(|x| x.0 == r).map(|x| &x.1);
            let loads = |r: Reg| matches!(of(r), Some(Inst::Load(a)) if a.buf == b);
            let dots: Vec<(Reg, Reg)> = (pass.reductions.iter())
                .filter_map(|red| match of(red.value) {
                    Some(&Inst::Binary(BinaryOp::Mul, y, _)) if loads(y) => Some((red.acc, y)),
                    _ => None,
                })
                .collect();
            for (dot, y) in dots {
                let [sum, by] = [(); 2].map(|_| new_reg(l));
                l.passes[at].reductions.push(Reduction {
                    acc: sum,
                    op: ReduceOp::Sum,
                    value: y,
                    wide: false,
                });
                for later in &mut l.passes[at + 1..] {
                    let next = later.mapped(|r| if r == dot { by } else { r });
                    if next != *later {
                        *later = next;
                        let mean = Inst::Binary(BinaryOp::Div, dot, sum);
                        later.insts.insert(0, (by, mean));
                    }
                }
            }
        }
    }
}

/// Lets kernel `k` store `b` once if it is a softmax, whose exps lie in `b`
/// until its last pass divides them. That pass then computes them again, so
/// f16 rounds only the result.
fn divide_at_once(p: &mut KernelProgram, k: usize, b: BufferId) {
    let KernelBody::Loop(l) = &p.kernels[k].body else {
        return;
    };
    let [.., exps, last] = &l.passes[..] else {
        return;
    };
    let ([(e, Inst::Load(from)), ..], [to]) = (&last.insts[..], &exps.stores[..]) else {
        return;
    };
    let same = to.access == *from && from.buf == b && from.index.is_none() && !to.accumulate;
    let stored = |l: &LoopNest| {
        let of = |a: &&crate::Access| a.buf == b;
        l.passes
            .iter()
            .flat_map(|pass| pass.accesses())
            .filter(of)
            .count()
    };
    if !same || exps.inner != last.inner || exps.limit != last.limit || stored(l) != 3 {
        return;
    }
    let (e, value, base) = (*e, to.value, l.regs.len() as u32);
    // Only the registers that the pass of the exps defines are new.
    let own = |r: Reg| exps.insts.iter().any(|x| x.0 == r);
    let again = exps.mapped(|r| if own(r) { Reg(r.0 + base) } else { r });
    let mut l = l.clone();
    l.regs.extend(l.regs.clone());
    let [.., exps, last] = &mut l.passes[..] else {
        unreachable!("found above")
    };
    exps.stores.clear();
    let new = Reg(value.0 + base);
    let mut rest = last.mapped(|r| if r == e { new } else { r });
    rest.insts.remove(0);
    rest.insts.splice(0..0, again.insts);
    *last = rest;
    p.kernel_mut(k).body = KernelBody::Loop(l);
}
