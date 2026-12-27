//! Kernels that run in the launch of a GEMV.
//!
//! A step that decodes one token at a time is hundreds of small
//! matrix-vector products with a little work on each result in between. On a
//! T4 a launch takes about as long as reading 1.3 MB of weights, so many of
//! these take longer to launch than to run. Two things need no launch:
//!
//! - [`With::Tail`]: a kernel that does something with each element of C on
//!   its own, such as an activation. The thread that stores the element has
//!   it in a register and goes on with it.
//! - [`With::Beside`]: a GEMV that needs nothing of the GEMVs in the launch
//!   and touches nothing that they store. The first blocks of the launch run
//!   one GEMV and the next blocks run the next one, all at the same time.
//!
//! The kernels stay in the program, each right after what it runs with, so
//! the program is still one that runs them in order. A kernel moves to
//! before others only if it touches nothing that they write and writes
//! nothing that they read. Each element goes through the same operations in
//! the same order, so every result keeps its bits.

use crate::{gemv, kernel};
use frugl_sched::{
    Access, BufKind, BufferId, Gemm, Kernel, KernelBody, KernelProgram, LoopNest, Pass, Touch,
    one_to_one,
};

/// How many launches back a kernel looks for the one it runs in.
const BACK: usize = 16;

/// Most offsets that the kernels of a launch may need: CUDA before 12.1
/// passes at most 4,096 bytes of arguments.
const ARGS: usize = 500;

/// What a kernel runs in.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum With {
    /// A launch of its own.
    Own,
    /// The threads that store the C of the last GEMV before it.
    Tail,
    /// Blocks of its own in the launch of the kernel before it.
    Beside,
}

/// The kernels of a launch.
struct Unit {
    kernels: Vec<(Kernel, With)>,
    touch: Touch,
}

/// The kernels of `p` in the order in which they run and what each runs in.
pub fn fuse(p: KernelProgram, addr: &[u64]) -> (KernelProgram, Vec<With>) {
    // What goes to another card has its place between two kernels.
    if !p.crossings().is_empty() {
        let own = vec![With::Own; p.kernels.len()];
        return (p, own);
    }
    let mut units: Vec<Unit> = Vec::new();
    for k in &p.kernels {
        let touch = Touch::of(&p, addr, k);
        let mut found = None;
        if movable(&p, k) {
            for (i, u) in units.iter().enumerate().rev().take(BACK) {
                if let Some(at) = place(&p, addr, u, k, &touch) {
                    found = Some((i, at));
                    break;
                }
                if touch.after(&u.touch) || matches!(u.kernels[0].0.body, KernelBody::Fetch(_)) {
                    break;
                }
            }
        }
        match found {
            Some((i, (at, with, k))) => {
                units[i].touch.extend(&touch);
                units[i].kernels.insert(at, (k, with));
            }
            None => units.push(Unit {
                kernels: vec![(k.clone(), With::Own)],
                touch,
            }),
        }
    }
    let all = units.into_iter().flat_map(|u| u.kernels);
    let (kernels, with) = all.unzip();
    (KernelProgram { kernels, ..p }, with)
}

/// True if `k` writes only temps and checks nothing, so that it may run
/// before a kernel that finds a bad index.
fn movable(p: &KernelProgram, k: &Kernel) -> bool {
    let temps = (k.writes().iter()).all(|&b| p.buffer(b).kind == BufKind::Temp);
    temps
        && match &k.body {
            KernelBody::Loop(l) => !kernel::reports(p, l),
            // The host brings the matrices of a table in host memory right
            // before the launch.
            KernelBody::Gemm(g) => gemv::beside(g) && !p.host.contains(&g.b.buf),
            _ => false,
        }
}

/// Where `k` goes in `u`, what it runs in there and `k` as it runs there.
fn place(
    p: &KernelProgram,
    addr: &[u64],
    u: &Unit,
    k: &Kernel,
    touch: &Touch,
) -> Option<(usize, With, Kernel)> {
    let KernelBody::Gemm(first) = &u.kernels[0].0.body else {
        return None;
    };
    if u.kernels.iter().map(|u| args(&u.0)).sum::<usize>() + args(k) > ARGS {
        return None;
    }
    if let KernelBody::Gemm(_) = &k.body {
        let ok = gemv::beside(first) && movable_c(p, first) && !touch.after(&u.touch);
        return ok.then(|| (u.kernels.len(), With::Beside, k.clone()));
    }
    let l = each(k)?;
    // The GEMV that it follows. The others in the launch run at the same
    // time.
    let gemvs = |(i, (o, _)): (usize, &(Kernel, With))| match &o.body {
        KernelBody::Gemm(g) => Some((i, g.clone())),
        _ => None,
    };
    let starts: Vec<(usize, Gemm)> = u.kernels.iter().enumerate().filter_map(gemvs).collect();
    for (j, (at, g)) in starts.iter().enumerate() {
        let end = starts.get(j + 1).map_or(u.kernels.len(), |s| s.0);
        let apart = (u.kernels.iter().enumerate())
            .filter(|(i, _)| !(*at..end).contains(i))
            .all(|(_, (o, _))| !touch.after(&Touch::of(p, addr, o)));
        let tail: Vec<&LoopNest> = (u.kernels[at + 1..end].iter())
            .filter_map(|(o, _)| match &o.body {
                KernelBody::Loop(l) => Some(l),
                _ => None,
            })
            .collect();
        if apart && follows(p, addr, g, &tail, &l) {
            let k = Kernel {
                body: KernelBody::Loop(l),
                ..k.clone()
            };
            return Some((end, With::Tail, k));
        }
    }
    None
}

/// The most offsets that `k` needs: one for each access of a loop, and for a
/// GEMV its operands, the scales of B, a pick and the limits.
fn args(k: &Kernel) -> usize {
    match &k.body {
        KernelBody::Loop(l) => l.passes.iter().map(|pass| pass.accesses().count()).sum(),
        KernelBody::Gemm(g) => {
            let more = [g.b.dtype.is_quantized(), g.pick.is_some()];
            3 + more.iter().filter(|&&m| m).count() + g.limits().count()
        }
        _ => 0,
    }
}

fn movable_c(p: &KernelProgram, g: &Gemm) -> bool {
    p.buffer(g.c.buf).kind == BufKind::Temp
}

/// The loops of `k` with all of them outer, if one thread can run each of its
/// iterations.
fn each(k: &Kernel) -> Option<LoopNest> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let rows: usize = l.outer.iter().product();
    let plain = |pass: &Pass| {
        pass.limit.is_none()
            && pass.reductions.is_empty()
            && pass.accesses().all(|a| a.index.is_none())
            && pass.stores.iter().all(|s| !s.accumulate)
    };
    if l.ordered > 0 || !(l.parallel || rows == 1) || !l.passes.iter().all(plain) {
        return None;
    }
    let mut l = l.clone();
    if let [pass] = &mut l.passes[..] {
        let ext = [&l.outer[..], &pass.inner[..]].concat();
        let own = |s: &frugl_sched::Store| one_to_one(&s.access.strides, &ext);
        if !pass.stores.iter().all(own) {
            return None;
        }
        l.outer = ext;
        pass.inner.clear();
    }
    l.parallel = true;
    l.passes.iter().all(|p| p.inner.is_empty()).then_some(l)
}

/// The element of the C of `g` that each iteration over `ext` stores, if C
/// has no gaps.
pub fn stored(g: &Gemm, ext: &[usize]) -> Option<Access> {
    let n: usize = ext.iter().product();
    let dense = (g.m == 1 || g.c.ld == g.n) && (g.batch == 1 || g.c.batch_stride == g.m * g.n);
    let below = |k: usize| ext[k + 1..].iter().product::<usize>() as isize;
    (dense && n == g.batch * g.m * g.n).then(|| Access {
        buf: g.c.buf,
        offset: g.c.offset as isize,
        strides: (0..ext.len()).map(below).collect(),
        index: None,
    })
}

/// True if the thread that stores an element of the C of `g` and runs an
/// iteration of `tail` can go on with one of `l`: they reach the same element
/// wherever one of them stores, and `l` stores nothing that other blocks of
/// `g` still read.
fn follows(p: &KernelProgram, addr: &[u64], g: &Gemm, tail: &[&LoopNest], l: &LoopNest) -> bool {
    let Some(c) = stored(g, &l.outer) else {
        return false;
    };
    if !gemv::fits(g)
        || g.beta != 0.0
        || g.n_limit.is_some()
        || tail.iter().any(|t| t.outer != l.outer)
    {
        return false;
    }
    fn accesses(l: &LoopNest) -> impl Iterator<Item = (&Access, bool)> {
        l.passes.iter().flat_map(|pass| {
            let loads = pass.accesses().count() - pass.stores.len();
            (pass.accesses().enumerate()).map(move |(i, a)| (a, i >= loads))
        })
    }
    let same = |a: &Access, b: &Access| {
        p.buffer(a.buf).dtype == p.buffer(b.buf).dtype && p.affine(addr, a) == p.affine(addr, b)
    };
    let before = || std::iter::once((&c, true)).chain(tail.iter().flat_map(|t| accesses(t)));
    let own = accesses(l)
        .all(|(b, sb)| before().all(|(a, sa)| !(sa || sb) || !p.overlap(addr, a, b) || same(a, b)));
    let range = |b: BufferId| (addr[b.index()], addr[b.index()] + p.buffer(b).bytes());
    let mut reads = vec![range(g.a.buf), range(g.b.buf)];
    reads.extend(g.pick.map(|i| range(i.buf)));
    reads.extend(g.limits().map(|l| range(l.buf)));
    let free = accesses(l).filter(|a| a.1).all(|(a, _)| {
        let (lo, hi) = range(a.buf);
        reads.iter().all(|&(l, h)| hi <= l || h <= lo)
    });
    own && free
}
