//! One loop shape for neighbouring kernels, so that more of them join.
//!
//! The joins after this one compare loops as written. A model writes the
//! same 8192 values as `[1, 1, 4, 2048]`, as `[4, 2048]` and as `[8192]`,
//! and none of these would join another. Here every loop kernel first loses
//! its loops of one iteration, and neighbouring loops that all its accesses
//! walk as one become one. Then the kernels of a run with the same number of
//! iterations are split at the same places. A split loop visits the same
//! elements in the same order, so every result keeps its bits.

use crate::{Launch, launch};
use frugl_sched::{Inst, Kernel, KernelBody, KernelProgram, LoopNest, Pass};

/// `p` with the loops of neighbouring kernels in one shape.
pub fn shape(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let mut kernels = p.kernels.clone();
    for k in &mut kernels {
        if let KernelBody::Loop(l) = &mut k.body
            && l.ordered == 0
            && l.passes.iter().all(|pass| pass.limit.is_none())
        {
            if launch(p, addr, l) == Launch::Elementwise {
                l.outer.append(&mut l.passes[0].inner);
                l.parallel = true;
            }
            flatten(l);
        }
    }
    let mut done = vec![false; kernels.len()];
    for i in 0..kernels.len() {
        let Some(mut shape) = extents(&kernels[i]).filter(|_| !done[i]) else {
            continue;
        };
        let n: usize = shape.iter().product();
        let mut run = vec![i];
        for (j, k) in kernels.iter().enumerate().skip(i + 1) {
            let Some(ext) = extents(k) else { break };
            match ext.iter().product::<usize>() {
                m if m < n => continue,
                m if m > n => break,
                _ => {}
            }
            let Some(both) = common(&shape, &ext) else {
                break;
            };
            shape = both;
            run.push(j);
        }
        for j in run {
            done[j] = true;
            if let KernelBody::Loop(l) = &mut kernels[j].body {
                let rows: usize = l.outer.iter().product();
                let mut n = 1;
                let outer = shape.iter().position(|e| {
                    n *= e;
                    n == rows
                });
                if let Some(k) = outer {
                    split(l, &shape[..=k]);
                }
            }
        }
    }
    for i in 1..kernels.len() {
        rows(&mut kernels, i - 1, i);
        rows(&mut kernels, i, i - 1);
    }
    KernelProgram {
        kernels,
        ..p.clone()
    }
}

/// Splits the outer loops of kernels `a` and `b`, which stand next to each
/// other, at the same places if `a` has loops in its rows and `b` has loops
/// over the same rows, alone or with more in them. The kernels on the other
/// side of `b` with the same loops as `b` are split with it.
fn rows(kernels: &mut [Kernel], a: usize, b: usize) {
    let (KernelBody::Loop(al), KernelBody::Loop(bl)) = (&kernels[a].body, &kernels[b].body) else {
        return;
    };
    let n: usize = al.outer.iter().product();
    let ends = (1..=bl.outer.len()).find(|&k| bl.outer[..k].iter().product::<usize>() == n);
    let shape = ends.and_then(|k| common(&al.outer, &bl.outer[..k]).map(|s| (s, k)));
    let Some((shape, k)) = shape.filter(|_| al.passes.iter().any(|pass| !pass.inner.is_empty()))
    else {
        return;
    };
    let old = bl.outer.clone();
    let wide = [&shape[..], &old[k..]].concat();
    if let KernelBody::Loop(l) = &mut kernels[a].body {
        split(l, &shape);
    }
    let away: Vec<usize> = match a < b {
        true => (b..kernels.len()).collect(),
        false => (0..=b).rev().collect(),
    };
    for k in away {
        match &mut kernels[k].body {
            KernelBody::Loop(l) if l.outer == old => split(l, &wide),
            _ => break,
        }
    }
}

/// The loops of the widest pass of `k` with the outer ones before them.
fn extents(k: &Kernel) -> Option<Vec<usize>> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let widest = l
        .passes
        .iter()
        .max_by_key(|p| p.inner.iter().product::<usize>())?;
    Some([&l.outer[..], &widest.inner[..]].concat())
}

/// The shape that both `a` and `b` split into, which have the same number of
/// iterations.
fn common(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let ends = |ext: &[usize]| {
        ext.iter()
            .rev()
            .scan(1, |n, e| {
                *n *= e;
                Some(*n)
            })
            .collect::<Vec<usize>>()
    };
    let mut all = [ends(a), ends(b)].concat();
    all.sort_unstable();
    all.dedup();
    let mut below = 1;
    let mut shape = Vec::new();
    for n in all {
        if n % below != 0 {
            return None;
        }
        shape.push(n / below);
        below = n;
    }
    shape.reverse();
    Some(shape)
}

/// The strides of everything in `pass` that walks the loops.
fn walks(pass: &mut Pass) -> impl Iterator<Item = &mut Vec<isize>> {
    let insts = pass.insts.iter_mut().filter_map(|(_, i)| match i {
        Inst::Load(a) => Some(&mut a.strides),
        Inst::Random { strides, .. } => Some(strides),
        _ => None,
    });
    insts.chain(pass.stores.iter_mut().map(|s| &mut s.access.strides))
}

/// True if an instruction of `pass` takes the index of loop `k`.
fn takes(pass: &Pass, k: usize) -> bool {
    (pass.insts.iter()).any(|(_, i)| matches!(i, Inst::Index(j) if *j == k))
}

/// Drops loop `k` of `pass`, whose index is always 0 or part of the next.
fn drop(pass: &mut Pass, k: usize) {
    walks(pass).for_each(|s| {
        s.remove(k);
    });
    for (_, i) in &mut pass.insts {
        match i {
            Inst::Index(j) if *j == k => *i = Inst::Const(0.0),
            Inst::Index(j) if *j > k => *j -= 1,
            _ => {}
        }
    }
}

/// Joins the loops of `l` that every access walks as one.
fn flatten(l: &mut LoopNest) {
    let goes = |pass: &mut Pass, k: usize, e: usize, next: Option<usize>| {
        e == 1
            || next.is_some_and(|n| {
                !takes(pass, k)
                    && !takes(pass, k + 1)
                    && walks(pass).all(|s| s[k] == s[k + 1] * n as isize)
            })
    };
    for k in (0..l.outer.len()).rev() {
        let (e, next) = (l.outer[k], l.outer.get(k + 1).copied());
        if l.passes.iter_mut().all(|pass| goes(pass, k, e, next)) {
            l.passes.iter_mut().for_each(|pass| drop(pass, k));
            l.outer.remove(k);
            if e > 1 {
                l.outer[k] *= e;
            }
        }
    }
    let outer = l.outer.len();
    for pass in &mut l.passes {
        for k in (0..pass.inner.len()).rev() {
            let (e, next) = (pass.inner[k], pass.inner.get(k + 1).copied());
            if goes(pass, outer + k, e, next) {
                drop(pass, outer + k);
                pass.inner.remove(k);
                if e > 1 {
                    pass.inner[k] *= e;
                }
            }
        }
    }
}

/// Splits the outer loops of `l` into `shape`, unless that cuts a loop whose
/// index an instruction takes.
fn split(l: &mut LoopNest, shape: &[usize]) {
    let r = l.outer.len();
    if l.outer == shape || l.ordered > 0 {
        return;
    }
    let below = |shape: &[usize], k: usize| shape[k + 1..].iter().product::<usize>();
    // Where each old loop is if it stays whole.
    let whole: Vec<Option<usize>> = (0..r)
        .map(|k| {
            let same = |&j: &usize| shape[j] == l.outer[k] && below(shape, j) == below(&l.outer, k);
            (0..shape.len()).find(same)
        })
        .collect();
    let cut = |k: usize| whole[k].is_none() && l.passes.iter().any(|pass| takes(pass, k));
    if (0..r).any(cut) {
        return;
    }
    for pass in &mut l.passes {
        for s in walks(pass) {
            let part = |k: usize| {
                // The old loop that new loop `k` is a part of.
                let mut n = 1;
                for (&e, &old) in l.outer.iter().zip(s.iter()).rev() {
                    if below(shape, k) < n * e {
                        return old * (below(shape, k) / n) as isize;
                    }
                    n *= e;
                }
                0
            };
            let to: Vec<isize> = (0..shape.len()).map(part).collect();
            s.splice(..r, to);
        }
        for (_, i) in &mut pass.insts {
            if let Inst::Index(k) = i {
                *k = match whole.get(*k) {
                    Some(at) => at.expect("no loop is cut whose index is taken"),
                    None => *k + shape.len() - r,
                };
            }
        }
    }
    l.outer = shape.to_vec();
}
