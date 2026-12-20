//! Removal of copies between the kernels of a GPU.
//!
//! A kernel that only copies a temp in another order is launched for
//! nothing in two cases. The first is when an earlier kernel made the same
//! copy. Both matmuls that read the gradient of an attention's output by
//! head copy it, and its gradient of the scores copies the values that the
//! forward pass copied. The second is when the loop kernel that computed
//! the temp could have stored its elements in the order of the copy, as the
//! gradients of the queries and keys can. Either way every kernel still
//! reads the same values, so every result keeps its bits. The step takes no
//! more memory: a buffer is gone for each one that lives longer.
//!
//! The kernels of an attention store and read their values in any order too.
//! The one of its gradients also stores those of the queries, keys and
//! values where a kernel after it puts them next to each other.

use crate::{Access, BufKind, BufferId, Inst, Kernel, KernelBody, KernelProgram, Pass};
use frugl_ir::BinaryOp;

/// A kernel that copies elements of one temp to another. The loops and the
/// accesses are those of its one pass.
struct Copy {
    extents: Vec<usize>,
    from: Access,
    to: Access,
}

/// Drops from `p` the copies that an earlier copy or the kernel before them
/// can stand in for. The buffers that nothing uses any more stay in the
/// list of buffers.
pub fn drop_copies(p: &mut KernelProgram) {
    share(p);
    store_in_place(p);
    store_parts(p);
}

/// `k` as a copy from a temp to a temp of the same dtype.
fn copy_of(p: &KernelProgram, k: &Kernel) -> Option<Copy> {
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
    let ok = to.value == *r
        && !to.accumulate
        && from.index.is_none()
        && to.access.index.is_none()
        && pass.reductions.is_empty()
        && l.ordered == 0
        && (x.kind, y.kind) == (BufKind::Temp, BufKind::Temp)
        && x.dtype == y.dtype;
    ok.then(|| Copy {
        extents: [&l.outer[..], &pass.inner[..]].concat(),
        from: from.clone(),
        to: to.access.clone(),
    })
}

/// The passes of `k` as copies, if each only stores what it loads or that
/// plus zeros.
fn parts_of(k: &Kernel) -> Option<Vec<Copy>> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let part = |pass: &Pass| {
        // The registers with the loaded value and those with zeros.
        let (mut from, mut same, mut zeros) = (None, Vec::new(), Vec::new());
        for (r, inst) in &pass.insts {
            match inst {
                Inst::Load(a) if from.is_none() && a.index.is_none() => {
                    from = Some(a);
                    same.push(*r);
                }
                Inst::Const(0.0) => zeros.push(*r),
                Inst::Binary(BinaryOp::Add, a, b) => match (zeros.contains(a), zeros.contains(b)) {
                    (true, true) => zeros.push(*r),
                    (true, false) | (false, true) => same.push(*r),
                    (false, false) => return None,
                },
                _ => return None,
            }
        }
        let (Some(from), [to]) = (from, &pass.stores[..]) else {
            return None;
        };
        let ok = same.contains(&to.value) && !to.accumulate && to.access.index.is_none();
        (ok && pass.reductions.is_empty()).then(|| Copy {
            extents: [&l.outer[..], &pass.inner[..]].concat(),
            from: from.clone(),
            to: to.access.clone(),
        })
    };
    let parts: Option<Vec<Copy>> = l.passes.iter().map(part).collect();
    parts.filter(|v| l.ordered == 0 && !v.is_empty())
}

/// The kernels that read or write each buffer, in order, and whether it is
/// an output.
struct Uses {
    kernels: Vec<Vec<usize>>,
    output: Vec<bool>,
}

impl Uses {
    fn of(p: &KernelProgram) -> Uses {
        let mut kernels: Vec<Vec<usize>> = vec![Vec::new(); p.buffers.len()];
        for (i, k) in p.kernels.iter().enumerate() {
            for b in k.reads().into_iter().chain(k.writes()) {
                let at = &mut kernels[b.index()];
                if at.last() != Some(&i) {
                    at.push(i);
                }
            }
        }
        let mut output = vec![false; p.buffers.len()];
        for (_, b) in &p.outputs {
            output[b.index()] = true;
        }
        Uses { kernels, output }
    }

    fn of_buffer(&self, b: BufferId) -> &[usize] {
        &self.kernels[b.index()]
    }

    /// True if only kernel `k` writes `b`, before anything reads it, and the
    /// caller does not read it after the step.
    fn made_by(&self, p: &KernelProgram, b: BufferId, k: usize) -> bool {
        let of = self.of_buffer(b);
        !self.output[b.index()]
            && of.first() == Some(&k)
            && (of[1..].iter()).all(|&i| !p.kernels[i].writes().contains(&b))
    }
}

/// Makes one copy of those that read the same elements of a temp in the
/// same order, if the temp is as large as the copy and nothing but such
/// copies reads it after the first. The copy then lives on in its place.
fn share(p: &mut KernelProgram) {
    let uses = Uses::of(p);
    let copies: Vec<Option<Copy>> = p.kernels.iter().map(|k| copy_of(p, k)).collect();
    let mut gone = vec![false; p.kernels.len()];
    for (i, c) in copies.iter().enumerate() {
        let Some(c) = c.as_ref().filter(|_| !gone[i]) else {
            continue;
        };
        let same = |j: usize| {
            copies[j].as_ref().is_some_and(|d| {
                (&d.extents, &d.from) == (&c.extents, &c.from)
                    && (d.to.offset, &d.to.strides) == (c.to.offset, &c.to.strides)
                    && p.buffer(d.to.buf).elems == p.buffer(c.to.buf).elems
                    && uses.made_by(p, d.to.buf, j)
            })
        };
        let from = c.from.buf;
        let later: Vec<usize> = (uses.of_buffer(from).iter().copied())
            .filter(|&j| j > i)
            .collect();
        if uses.output[from.index()]
            || p.buffer(c.to.buf).elems != p.buffer(from).elems
            || !same(i)
            || !later.iter().all(|&j| same(j))
        {
            continue;
        }
        for j in later {
            gone[j] = true;
            let old = copies[j].as_ref().expect("a copy").to.buf;
            for &k in &uses.of_buffer(old)[1..] {
                p.kernels[k].rename(old, c.to.buf);
            }
        }
    }
    retain(p, &gone);
}

/// `k` with its accesses of buffer `x` at the places that `order` gives
/// them in `y`.
fn moved(k: &Kernel, x: BufferId, y: BufferId, order: &Order) -> Option<KernelBody> {
    let to = |a: &mut Access, extents: &[usize]| {
        let at = order.apply(a, extents);
        at.map(|(offset, strides)| {
            *a = Access {
                buf: y,
                offset,
                strides,
                index: None,
            };
        })
    };
    let mut body = k.body.clone();
    match &mut body {
        KernelBody::Loop(l) if l.ordered == 0 => {
            for pass in &mut l.passes {
                let extents = [&l.outer[..], &pass.inner[..]].concat();
                for a in pass.accesses_mut().filter(|a| a.buf == x) {
                    to(a, &extents)?;
                }
            }
        }
        KernelBody::Attention(a) => {
            let columns: Vec<usize> = a.accesses().iter().map(|a| a.1).collect();
            let extents: Vec<_> = columns.iter().map(|&c| a.extents(c)).collect();
            for (a, extents) in a.accesses_mut().into_iter().zip(extents) {
                if a.buf == x {
                    to(a, &extents)?;
                }
            }
        }
        _ => return None,
    }
    Some(body)
}

fn attends(k: &Kernel) -> bool {
    matches!(k.body, KernelBody::Attention(_))
}

/// Where a kernel computes a temp that only a copy and the kernels of
/// attentions read, whole, makes the kernel store the elements where the
/// copy puts them.
fn store_in_place(p: &mut KernelProgram) {
    let uses = Uses::of(p);
    let mut gone = vec![false; p.kernels.len()];
    for j in 0..p.kernels.len() {
        let Some(c) = copy_of(p, &p.kernels[j]) else {
            continue;
        };
        let (x, y) = (c.from.buf, c.to.buf);
        let all = uses.of_buffer(x);
        let i = all[0];
        let others = all[1..].iter().filter(|&&k| k != j);
        if gone[i]
            || !others.into_iter().all(|&k| attends(&p.kernels[k]))
            || !uses.made_by(p, x, i)
            || !uses.made_by(p, y, j)
        {
            continue;
        }
        let Some(order) = Order::of(&c, p.buffer(x).elems) else {
            continue;
        };
        let users: Vec<usize> = all.iter().copied().filter(|&k| k != j).collect();
        let bodies: Option<Vec<KernelBody>> = (users.iter())
            .map(|&k| moved(&p.kernels[k], x, y, &order))
            .collect();
        if let Some(bodies) = bodies {
            for (k, body) in users.into_iter().zip(bodies) {
                p.kernels[k].body = body;
            }
            gone[j] = true;
        }
    }
    retain(p, &gone);
}

/// Where a loop kernel only puts temps next to each other that one kernel of
/// an attention stored, makes that kernel store them there. The loop kernel
/// may add zeros to them, as the sum of the gradients of slices does.
fn store_parts(p: &mut KernelProgram) {
    let uses = Uses::of(p);
    let mut gone = vec![false; p.kernels.len()];
    for j in 0..p.kernels.len() {
        let Some(parts) = parts_of(&p.kernels[j]) else {
            continue;
        };
        let (i, y) = (uses.of_buffer(parts[0].from.buf)[0], parts[0].to.buf);
        let elems = |b: BufferId| p.buffer(b).elems;
        let ok = attends(&p.kernels[i])
            && uses.made_by(p, y, j)
            && parts.iter().map(|c| elems(c.from.buf)).sum::<usize>() == elems(y)
            && parts.iter().all(|c| {
                let x = c.from.buf;
                c.to.buf == y
                    && uses.of_buffer(x) == [i, j]
                    && uses.made_by(p, x, i)
                    && p.buffer(x).kind == BufKind::Temp
                    && p.buffer(x).dtype == p.buffer(y).dtype
            });
        if !ok {
            continue;
        }
        let mut k = p.kernels[i].clone();
        let stored = parts.iter().all(|c| {
            let x = c.from.buf;
            let body = Order::of(c, elems(x)).and_then(|o| moved(&k, x, y, &o));
            body.map(|b| k.body = b).is_some()
        });
        if stored {
            p.kernels[i] = k;
            gone[j] = true;
        }
    }
    retain(p, &gone);
}

fn retain(p: &mut KernelProgram, gone: &[bool]) {
    let mut gone = gone.iter();
    p.kernels.retain(|_| !gone.next().expect("one per kernel"));
}

/// The order a copy puts the elements of a buffer in: the index of an
/// element has a digit for each loop of the copy, and the element goes to
/// the sum of the digits times the strides of the copy's store.
struct Order {
    /// The extent of each digit, its stride and that of the store, from the
    /// largest stride to the smallest.
    digits: Vec<(isize, isize, isize)>,
    to: isize,
}

impl Order {
    /// The order of `c` if it reads each of `elems` elements once.
    fn of(c: &Copy, elems: usize) -> Option<Order> {
        let mut digits: Vec<(isize, isize, isize)> = (c.extents.iter())
            .zip(c.from.strides.iter().zip(&c.to.strides))
            .filter(|(n, _)| **n > 1)
            .map(|(&n, (&s, &t))| (n as isize, s, t))
            .collect();
        digits.sort_by_key(|d| std::cmp::Reverse(d.1));
        let mut next = 1;
        for &(n, s, _) in digits.iter().rev() {
            if s != next {
                return None;
            }
            next *= n;
        }
        (next == elems as isize && c.from.offset == 0).then_some(Order {
            digits,
            to: c.to.offset,
        })
    }

    /// The offset and strides with which an access over loops of `extents`
    /// reaches the elements of `a` once they are in this order, if the loops
    /// never carry from one digit to the next.
    fn apply(&self, a: &Access, extents: &[usize]) -> Option<(isize, Vec<isize>)> {
        if a.index.is_some() {
            return None;
        }
        let split = |mut v: isize| -> Option<Vec<isize>> {
            let digit = |&(n, s, _): &(isize, isize, isize)| {
                let d = v / s;
                v -= d * s;
                (0..n).contains(&d).then_some(d)
            };
            self.digits.iter().map(digit).collect()
        };
        let at = |digits: &[isize]| -> isize {
            digits.iter().zip(&self.digits).map(|(d, x)| d * x.2).sum()
        };
        let mut most = split(a.offset)?;
        let offset = self.to + at(&most);
        let mut strides = Vec::with_capacity(a.strides.len());
        for (&s, &n) in a.strides.iter().zip(extents) {
            if n <= 1 {
                strides.push(0);
                continue;
            }
            let step = split(s)?;
            for (m, d) in most.iter_mut().zip(&step) {
                *m += d * (n as isize - 1);
            }
            strides.push(at(&step));
        }
        (most.iter().zip(&self.digits))
            .all(|(m, d)| *m < d.0)
            .then_some((offset, strides))
    }
}
