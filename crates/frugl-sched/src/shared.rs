//! One f16 value of each activation that frozen weights multiply, for
//! [`Target::Cuda`](crate::Target::Cuda).
//!
//! A training step rounds what frozen weights in bf16, f16 or q4 multiply
//! to f16 for the tensor cores of the GPU. Each such GEMM did that for
//! itself: it read the activation once to find its largest magnitude and
//! once to round it. The query, key and value of a layer multiply the same
//! value, and so do the matrices that LoRA adds to them. [`share`] rounds
//! the activation once, right after the kernel that computes it, and every
//! matmul that multiplies it reads that copy. The backward pass then keeps
//! half the bytes. A value that a loop of the backward pass reads is left
//! alone, since it would be kept in f32 as well.
//!
//! The copy holds the value times a scale of its own, as a gradient has in
//! [`half`](crate::half). So no value is too large for f16, and a value
//! whose largest magnitude is small keeps its bits too.
//!
//! Which GEMMs read f16 depends on the values they multiply and not on the
//! kernels around them. So a plan that computes an activation again gets the
//! same bits.

use crate::half::{GEMV_ROWS, copy, copy_scaled, factors, scale_by, stored, temp, widen};
use crate::heads::{Heads, halve_heads, operands};
use crate::schedule::{access, is_view};
use crate::{
    BufKind, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, Matrix, Pass, Reg, one_to_one,
};
use frugl_ir::{BinaryOp, DType, Graph, Node, NodeId, Op, Phase};
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::mem::discriminant;
use std::sync::Arc;

/// Stores the activations that frozen weights multiply in f16 after the loop
/// that computes them, and lets the GEMMs read them there. `p` is the program of
/// `g`, whose nodes have these `numbers`. A program that does not train keeps
/// its f32 values: the held-out loss is computed in f32.
pub(crate) fn share(p: &mut KernelProgram, g: &Graph, numbers: Numbers) {
    // The loss in pieces has nodes of the backward pass even without one, and
    // then the graph gives nothing but the loss.
    let backward = g.nodes.iter().any(|n| n.origin.phase == Phase::Backward);
    let only_loss = g.updates.is_empty() && g.outputs.iter().all(|o| g.ty(o.node).elems() == 1);
    if !backward || only_loss {
        return;
    }
    logits(p, g);
    let values = Values::of(g, numbers);
    halve_heads(p, g, &values.number, &values.heads);
    if values.shared.is_empty() {
        return;
    }
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); p.buffers.len()];
    let mut writers = readers.clone();
    for (i, k) in p.kernels.iter().enumerate() {
        let add = |of: &mut Vec<Vec<usize>>, b: BufferId| {
            let of = &mut of[b.index()];
            if of.last() != Some(&i) {
                of.push(i);
            }
        };
        k.each_read(|b| add(&mut readers, b));
        k.each_write(|b| add(&mut writers, b));
    }
    // The kernels to run before and after each one.
    let mut before: Vec<Vec<Kernel>> = vec![Vec::new(); p.kernels.len()];
    let mut after = before.clone();
    for b in (0..p.buffers.len()).map(|b| BufferId(b as u32)) {
        let &[maker] = &writers[b.index()][..] else {
            continue;
        };
        if p.buffer(b).dtype != DType::F32 || !makes(p, maker, b) {
            continue;
        }
        // The GEMMs that read it in f16, and the operand of each.
        let gemms: Vec<(usize, usize)> = (readers[b.index()].iter())
            .filter_map(|&i| {
                let KernelBody::Gemm(m) = &p.kernels[i].body else {
                    return None;
                };
                let o = (0..2).find(|&o| [&m.a, &m.b][o].buf == b)?;
                (values.multiplied(g, &p.kernels[i].nodes) && fits(p, m, o)).then_some((i, o))
            })
            .collect();
        if gemms.is_empty() {
            continue;
        }
        let x = p.buffer(b).clone();
        let origin = p.kernels[maker].origin.clone();
        let only = gemms.len() == readers[b.index()].len();
        let only = only && p.outputs.iter().all(|(_, o)| *o != b);
        let direct = only.then(|| copy_scaled(p, maker, b, &origin)).flatten();
        let (half, scale) = match direct {
            Some((scale, find)) => {
                before[maker].extend(find);
                (b, Some(scale))
            }
            None => {
                let name = format!("{} in f16", x.name);
                let half = temp(p, name, DType::F16, x.elems, &origin);
                let (scale, kernels) = copy(p, b, half, Some(Some(maker)), &origin);
                after[maker].extend(kernels);
                (half, scale)
            }
        };
        let mut made: Vec<([f32; 2], BufferId)> = Vec::new();
        for (i, o) in gemms {
            let KernelBody::Gemm(m) = &mut p.kernel_mut(i).body else {
                unreachable!("kernel {i} is a GEMM")
            };
            let operand = if o == 0 { &mut m.a } else { &mut m.b };
            (operand.buf, operand.dtype) = (half, DType::F16);
            let by = [m.alpha, m.beta];
            let known = made.iter().find(|(k, _)| *k == by).map(|k| k.1);
            let f = known.unwrap_or_else(|| {
                let name = format!("factors of {}", x.name);
                let (f, store) = factors(p, name, ([scale, None], by), &origin);
                after[maker].push(store);
                made.push((by, f));
                f
            });
            if let KernelBody::Gemm(m) = &mut p.kernel_mut(i).body {
                m.factors = Some(f);
            }
        }
    }
    let kernels = std::mem::take(&mut p.kernels);
    for ((k, before), after) in kernels.into_iter().zip(before).zip(after) {
        p.kernels.extend(before.into_iter().map(Arc::new));
        p.kernels.push(k);
        p.kernels.extend(after.into_iter().map(Arc::new));
    }
}

/// Stores the gradient of the logits in f16 only, if frozen weights of the
/// head multiply it and nothing else reads it. No value of it is larger than
/// the gradient of its row's loss, which each is multiplied by, so its scale
/// is known before the kernel that computes it runs. That kernel stores half
/// the bytes and nothing goes over them again to round them. The values are far
/// below that bound where every row of a batch has a loss near 0. f16 holds them
/// down to a loss of 1e-7, about the last one that f32 tells from 0.
fn logits(p: &mut KernelProgram, g: &Graph) {
    let mut i = 0;
    while i < p.kernels.len() {
        let before = logits_of(p, g, i).unwrap_or_default();
        let at = i;
        i += before.len() + 1;
        p.kernels.splice(at..at, before.into_iter().map(Arc::new));
    }
}

/// Does what [`logits`] says for kernel `i` and returns the kernels to run
/// before it, or changes nothing.
fn logits_of(p: &mut KernelProgram, g: &Graph, i: usize) -> Option<Vec<Kernel>> {
    let k = &p.kernels[i];
    let is_grad = |n: &&NodeId| matches!(g.node(**n).op, Op::SoftmaxXentBwd { .. });
    k.nodes.iter().find(is_grad)?;
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    // The first pass loads the gradient of the row's loss, as the last of its
    // sums, and the second stores the products with it.
    let [first, second, ..] = &l.passes[..] else {
        return None;
    };
    let ([.., by], [store]) = (&first.reductions[..], &second.stores[..]) else {
        return None;
    };
    let of = |pass: &Pass, r: Reg| pass.insts.iter().find(|x| x.0 == r).map(|x| x.1.clone());
    let Some(Inst::Load(from)) = of(first, by.value) else {
        return None;
    };
    let times =
        matches!(of(second, store.value)?, Inst::Binary(BinaryOp::Mul, _, r) if r == by.acc);
    let b = store.access.buf;
    let uses = |k: &Kernel| k.reads_from(b) || k.writes_to(b);
    let users: Vec<usize> = (0..p.kernels.len())
        .filter(|&u| u != i && uses(&p.kernels[u]))
        .collect();
    let by_weights = |u: &usize| match &p.kernels[*u].body {
        KernelBody::Gemm(m) => {
            m.a.buf == b
                && narrow(m.b.dtype)
                && p.buffer(m.b.buf).kind == BufKind::Param
                && fits(p, m, 0)
        }
        _ => false,
    };
    let only = times
        && p.buffer(b).kind == BufKind::Temp
        && p.buffer(b).dtype == DType::F32
        && p.outputs.iter().all(|(_, o)| *o != b)
        && p.buffer(from.buf).dtype == DType::F32
        && !k.reads_from(b);
    if users.is_empty() || !only || !users.iter().all(by_weights) {
        return None;
    }
    let (name, origin) = (p.buffer(b).name.clone(), k.origin.clone());
    let (scale, mut before) = scale_by(p, from.buf, &name, &origin);
    p.buffers[b.index()].dtype = DType::F16;
    let KernelBody::Loop(l) = &mut p.kernel_mut(i).body else {
        unreachable!("kernel {i} is a loop")
    };
    let [factor, scaled] = [0, 1].map(|n| Reg((l.regs.len() + n) as u32));
    l.regs.extend([DType::F32; 2]);
    let (rows, first) = (l.outer.len(), &mut l.passes[0]);
    let by = first.reductions.last_mut().expect("found above");
    first.insts.extend([
        (factor, Inst::Load(access(scale, 0, vec![0; rows]))),
        (scaled, Inst::Binary(BinaryOp::Mul, by.value, factor)),
    ]);
    by.value = scaled;
    for u in users {
        let KernelBody::Gemm(m) = &p.kernels[u].body else {
            unreachable!("kernel {u} is a GEMM")
        };
        let key = ([Some(scale), None], [m.alpha, m.beta]);
        let (f, store) = factors(p, format!("factors of {name}"), key, &origin);
        before.push(store);
        if let KernelBody::Gemm(m) = &mut p.kernel_mut(u).body {
            (m.a.dtype, m.factors) = (DType::F16, Some(f));
        }
    }
    Some(before)
}

/// The values of a graph that frozen weights multiply.
struct Values {
    /// A number for each node, the same for a node and a copy that computes
    /// its value again.
    number: Vec<usize>,
    /// The numbers of the values that frozen weights and another matmul
    /// multiply and that the backward pass reads in matmuls only.
    shared: HashSet<usize>,
    /// The matmuls of attention in f16.
    heads: Heads,
}

impl Values {
    fn of(g: &Graph, Numbers { number, count }: Numbers) -> Values {
        let mut shared: HashSet<usize> = by_frozen(g).map(|x| number[x]).collect();
        // A copy for one matmul saves nothing.
        let mut matmuls = vec![0; count];
        for n in g
            .nodes
            .iter()
            .filter(|n| n.origin.phase != Phase::Recompute)
        {
            if matches!(n.op, Op::MatMul { .. }) {
                n.args
                    .iter()
                    .for_each(|a| matmuls[number[root(g, *a)]] += 1);
            }
        }
        shared.retain(|&x| matmuls[x] > 1);
        // One that a loop of the backward pass reads too stays in f32 until
        // then, so a copy would take more memory.
        let loops = (g.nodes.iter())
            .filter(|n| n.origin.phase == Phase::Backward && !is_view(&n.op))
            .filter(|n| !matches!(n.op, Op::MatMul { .. }));
        for a in loops.flat_map(|n| &n.args) {
            shared.remove(&number[root(g, *a)]);
        }
        let heads = Heads::of(g, &number);
        Values {
            number,
            shared,
            heads,
        }
    }

    /// True if one of `nodes` is a matmul of a value that frozen weights
    /// multiply.
    fn multiplied(&self, g: &Graph, nodes: &[NodeId]) -> bool {
        let shared = |a: &NodeId| self.shared.contains(&self.number[root(g, *a)]);
        (nodes.iter().map(|&n| g.node(n)))
            .any(|n| matches!(n.op, Op::MatMul { .. }) && n.args.iter().any(shared))
    }
}

/// A number for each node, the same for a node and a copy that computes its
/// value again, and the count of the numbers.
pub(crate) struct Numbers {
    number: Vec<usize>,
    count: usize,
}

/// The [`Numbers`] of `g`.
pub(crate) fn numbers(g: &Graph) -> Numbers {
    fn args<'a>(n: &'a Node, number: &'a [usize]) -> impl Iterator<Item = usize> {
        n.args.iter().map(|a| number[a.index()])
    }
    // The last node with a number of its own for each hash of an op and its
    // arguments, and the one before each of them with the same hash.
    let mut last: HashMap<u64, usize> = HashMap::new();
    let mut before: Vec<Option<usize>> = vec![None; g.nodes.len()];
    let mut number: Vec<usize> = Vec::with_capacity(g.nodes.len());
    let mut count = 0;
    for (i, n) in g.nodes.iter().enumerate() {
        let mut h = DefaultHasher::new();
        discriminant(&n.op).hash(&mut h);
        args(n, &number).for_each(|a| h.write_usize(a));
        let same = |m: &Node| {
            args(n, &number).eq(args(m, &number))
                && n.ty == m.ty
                && match (&n.op, &m.op) {
                    (Op::Const(a), Op::Const(b)) => a.to_bits() == b.to_bits(),
                    (a, b) => a == b,
                }
        };
        let first = last.entry(h.finish()).or_insert(i);
        let mut alike = (*first != i).then_some(*first);
        while let Some(m) = alike.filter(|&m| !same(&g.nodes[m])) {
            alike = before[m];
        }
        number.push(match alike {
            Some(m) => number[m],
            None => {
                before[i] = (*first != i).then_some(*first);
                *first = i;
                count += 1;
                count - 1
            }
        });
    }
    Numbers { number, count }
}

/// For the gradient of a softmax cross-entropy, the node of the losses of
/// the same logits and targets, also if a budget computes the logits again.
pub(crate) fn losses(g: &Graph, numbers: &Numbers) -> Vec<Option<NodeId>> {
    let same = |a: &[NodeId], b: &[NodeId]| {
        let of = |n: &NodeId| numbers.number[n.index()];
        a.iter().map(of).eq(b.iter().map(of))
    };
    let mut losses: Vec<Option<NodeId>> = vec![None; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        if let Op::SoftmaxXentBwd { classes } = n.op {
            losses[i] = (g.nodes[..i].iter())
                .position(|l| l.op == (Op::SoftmaxXent { classes }) && same(&l.args, &n.args[..2]))
                .map(|l| NodeId(l as u32));
        }
    }
    losses
}

/// The nodes whose values [`share`] may store in f16, in this step or in one
/// that computes some of them again.
pub fn may_be_f16(g: &Graph) -> impl Iterator<Item = usize> {
    by_frozen(g).chain(operands(g))
}

/// The values of the forward pass that frozen weights multiply, as node
/// indices.
pub fn by_frozen(g: &Graph) -> impl Iterator<Item = usize> {
    (g.nodes.iter())
        .filter(|n| matches!(n.op, Op::MatMul { .. }) && n.origin.phase == Phase::Forward)
        .filter(|n| frozen(g, n.args[1]))
        .map(|n| root(g, n.args[0]))
}

/// Whether [`share`] may store each value of `g` in f16.
pub fn in_f16(g: &Graph) -> Vec<bool> {
    let Values {
        number,
        shared,
        heads,
    } = Values::of(g, numbers(g));
    let half = |n: &usize| shared.contains(n) || heads.multiply(*n);
    number.iter().map(half).collect()
}

/// The node that `n` is a view of.
pub(crate) fn root(g: &Graph, n: NodeId) -> usize {
    let mut i = n.index();
    while is_view(&g.nodes[i].op) {
        i = g.nodes[i].args[0].index();
    }
    i
}

/// True if `n` reads a param that a CUDA step multiplies by in f16 as it is
/// stored. One in q8 is widened to f32.
fn frozen(g: &Graph, n: NodeId) -> bool {
    let mut n = &g.nodes[root(g, n)];
    if n.op == Op::Cast {
        n = &g.nodes[root(g, n.args[0])];
    }
    matches!(n.op, Op::Param(_)) && narrow(n.ty.dtype)
}

fn narrow(d: DType) -> bool {
    matches!(d, DType::F16 | DType::BF16 | DType::Q4)
}

/// True if `m` can read its operand `o` in f16: it is a cuBLAS call and its
/// other operand is frozen weights or no larger, as a matrix of LoRA is. That
/// one is rounded to f16 for this GEMM alone.
fn fits(p: &KernelProgram, m: &Gemm, o: usize) -> bool {
    let (x, other) = if o == 0 { (&m.a, &m.b) } else { (&m.b, &m.a) };
    let elems = |o: usize| stored(m)[o].iter().product::<usize>();
    let weights = o == 0 && narrow(other.dtype) && p.buffer(other.buf).kind == BufKind::Param;
    (m.batch == 1 && m.m > GEMV_ROWS)
        && (m.pick.is_none() && m.factors.is_none() && m.limits().next().is_none())
        && (x.buf != other.buf && x.buf != m.c.buf)
        && (weights || other.dtype == DType::F32 && elems(1 - o) <= elems(o))
}

/// Lets the GEMMs of a LoRA step read what the graph itself stores in f16. A
/// GEMM that reads no f16 there gets a copy in f32.
pub(crate) fn read_halves(p: &mut KernelProgram) {
    let mut made: Vec<([f32; 2], BufferId)> = Vec::new();
    let mut first: Vec<Kernel> = Vec::new();
    let mut before: Vec<Vec<Kernel>> = vec![Vec::new(); p.kernels.len()];
    for (i, before) in before.iter_mut().enumerate() {
        let KernelBody::Gemm(m) = &p.kernels[i].body else {
            continue;
        };
        let half = |x: &Matrix| x.dtype == DType::F16 && p.buffer(x.buf).kind == BufKind::Temp;
        let (a, b) = (half(&m.a), half(&m.b));
        if m.factors.is_some() || !a && !b {
            continue;
        }
        let plain = m.m > GEMV_ROWS && m.pick.is_none() && m.limits().next().is_none();
        let origin = p.kernels[i].origin.clone();
        if a && b && plain || a != b && fits(p, m, b as usize) {
            let by = [m.alpha, m.beta];
            let known = made.iter().find(|(k, _)| *k == by).map(|k| k.1);
            let f = known.unwrap_or_else(|| {
                let (f, store) = factors(p, "factors".into(), ([None; 2], by), &origin);
                first.push(store);
                made.push((by, f));
                f
            });
            if let KernelBody::Gemm(m) = &mut p.kernel_mut(i).body {
                m.factors = Some(f);
            }
        } else if a {
            let x = m.a.buf;
            let (name, elems) = (format!("{} in f32", p.buffer(x).name), p.buffer(x).elems);
            let wide = temp(p, name, DType::F32, elems, &origin);
            before.push(widen(x, wide, elems, &origin));
            if let KernelBody::Gemm(m) = &mut p.kernel_mut(i).body {
                (m.a.buf, m.a.dtype) = (wide, DType::F32);
            }
        }
    }
    let kernels = std::mem::take(&mut p.kernels);
    p.kernels.extend(first.into_iter().map(Arc::new));
    for (k, before) in kernels.into_iter().zip(before) {
        p.kernels.extend(before.into_iter().map(Arc::new));
        p.kernels.push(k);
    }
}

/// Lets the GEMMs of a LoRA step store in f16 what a loop only casts to f16.
/// Then the loops of that pass that read such a product fail the step if one
/// of its values overflowed. A gradient that no loop of the backward pass reads
/// keeps its cast, which checks it: an update that found the overflow would come
/// after those of other params.
///
/// The loop has to read the whole product, and each GEMM that adds to it has
/// to take operands in f16: a stored A, frozen weights in f16, or two
/// matrices that are small next to the product, as the update of a LoRA has.
pub(crate) fn store_halves(p: &mut KernelProgram) {
    let mut casts: HashMap<BufferId, (usize, BufferId)> = (p.kernels.iter().enumerate())
        .filter_map(|(i, k)| cast_of(p, k).map(|(from, to)| (from, (i, to))))
        .collect();
    p.outputs.iter().for_each(|(_, b)| _ = casts.remove(b));
    for (i, k) in p.kernels.iter().enumerate() {
        for b in [k.reads(), k.writes()].concat() {
            let adds = |at| matches!(&k.body, KernelBody::Gemm(m) if i < at && m.c.buf == b && rounds(p, m));
            if casts.get(&b).is_some_and(|c| c.0 != i && !adds(c.0)) {
                casts.remove(&b);
            }
        }
    }
    let looped: HashSet<BufferId> = (p.kernels.iter())
        .filter(|k| k.origin.phase == Phase::Backward && matches!(k.body, KernelBody::Loop(_)))
        .flat_map(|k| k.reads())
        .collect();
    casts.retain(|_, (i, to)| p.kernels[*i].origin.phase != Phase::Backward || looped.contains(to));
    for i in 0..p.kernels.len() {
        let KernelBody::Gemm(m) = &p.kernels[i].body else {
            continue;
        };
        if let Some(&(_, to)) = casts.get(&m.c.buf)
            && let KernelBody::Gemm(m) = &mut p.kernel_mut(i).body
        {
            (m.c.buf, m.c.dtype) = (to, DType::F16);
        }
    }
    let gone: HashSet<usize> = casts.values().map(|c| c.0).collect();
    let mut at = 0..p.kernels.len();
    p.kernels
        .retain(|_| at.next().is_some_and(|i| !gone.contains(&i)));
    // An infinity in an operand makes every sum that it is in infinite or
    // NaN, so a product that only GEMMs read is checked where theirs is.
    let mut open: HashSet<BufferId> = HashSet::new();
    for i in 0..p.kernels.len() {
        if !matches!(p.kernels[i].origin.phase, Phase::Forward | Phase::Backward) {
            continue;
        }
        match &p.kernels[i].body {
            KernelBody::Gemm(m) => {
                let spreads = [&m.a, &m.b, &m.c].iter().any(|x| open.contains(&x.buf));
                if spreads || m.c.dtype == DType::F16 {
                    open.insert(m.c.buf);
                }
            }
            KernelBody::Loop(_) if p.kernels[i].reads().iter().any(|b| open.contains(b)) => {
                let KernelBody::Loop(l) = &mut p.kernel_mut(i).body else {
                    unreachable!("kernel {i} is a loop")
                };
                for pass in &mut l.passes {
                    let loads = pass.insts.iter().filter_map(|(r, i)| match i {
                        Inst::Load(a) if open.contains(&a.buf) => Some(*r),
                        _ => None,
                    });
                    pass.finite = loads.collect();
                }
            }
            _ => {}
        }
    }
}

/// The temp in f32 and the one in f16 of a loop that only casts all of the
/// first to the second.
fn cast_of(p: &KernelProgram, k: &Kernel) -> Option<(BufferId, BufferId)> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let [pass] = &l.passes[..] else {
        return None;
    };
    let ([(r, Inst::Load(from))], [to]) = (&pass.insts[..], &pass.stores[..]) else {
        return None;
    };
    let (x, y) = (p.buffer(from.buf), p.buffer(to.access.buf));
    let extents = [&l.outer[..], &pass.inner[..]].concat();
    let whole = extents.iter().product::<usize>() == x.elems
        && x.elems == y.elems
        && one_to_one(&from.strides, &extents);
    let same = (from.offset, &from.strides) == (to.access.offset, &to.access.strides);
    let plain = to.value == *r && !to.accumulate && from.index.is_none();
    let kinds = (x.kind, y.kind) == (BufKind::Temp, BufKind::Temp);
    let dtypes = (x.dtype, y.dtype) == (DType::F32, DType::F16);
    (whole && same && plain && kinds && dtypes && to.access.index.is_none())
        .then_some((from.buf, to.access.buf))
}

/// True if `m` can store its C in f16, for which cuBLAS takes A and B in f16
/// only.
fn rounds(p: &KernelProgram, m: &Gemm) -> bool {
    let plain = m.m > GEMV_ROWS && m.pick.is_none() && m.limits().next().is_none();
    let [a, b] = [&m.a, &m.b].map(|x| x.dtype);
    let elems = |o: usize| stored(m)[o].iter().product::<usize>();
    let whole = m.beta == 0.0 || m.beta == 1.0;
    let weights = b == DType::F16 && p.buffer(m.b.buf).kind == BufKind::Param;
    let small = b == DType::F32 && m.batch == 1 && 2 * (elems(0) + elems(1)) <= m.m * m.n;
    plain
        && match a {
            DType::F16 => m.factors.is_some(),
            _ => m.factors.is_none() && whole && (weights || small),
        }
}

/// True if kernel `k` is a loop of the forward pass, or of one that computes
/// it again, that stores each element of temp `b` once.
fn makes(p: &KernelProgram, k: usize, b: BufferId) -> bool {
    let phase = p.kernels[k].origin.phase;
    matches!(phase, Phase::Forward | Phase::Recompute) && stores_once(p, k, b)
}

/// True if kernel `k` is a loop that stores each element of temp `b` once.
pub(crate) fn stores_once(p: &KernelProgram, k: usize, b: BufferId) -> bool {
    let k = &p.kernels[k];
    let KernelBody::Loop(l) = &k.body else {
        return false;
    };
    p.buffer(b).kind == BufKind::Temp
        && k.reads().binary_search(&b).is_err()
        && l.ordered == 0
        && l.passes.iter().all(|pass| {
            let mut to = pass.stores.iter().filter(|s| s.access.buf == b);
            to.all(|s| pass.limit.is_none() && !s.accumulate && s.access.index.is_none())
        })
}
