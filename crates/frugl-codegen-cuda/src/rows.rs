//! Joining of kernels over the same rows into one kernel with a block per
//! row, so that a step launches fewer kernels.
//!
//! An RMS norm sums the squares of each row in one kernel, takes the
//! reciprocal square root of the mean in a second and scales the row by it
//! in a third. Its gradient takes four more. Each kernel reads what the one
//! before it stored for the same row. They can instead be the passes of one
//! row kernel (see [`Launch::Rows`]). Its threads wait for each other
//! between passes so that each pass sees what the passes before it stored.
//!
//! A run starts at a row kernel with reductions over more than one row:
//! its outer loops are the rows. A run over one row is left to `group.rs`.
//! A kernel joins a run if its loops start with the rows. One with
//! reductions has to have just the rows as its outer loops. One without
//! has to be parallel or elementwise. A parallel kernel moves its outer
//! loops after the rows into each of its passes, which keeps what it
//! computes as in `group.rs`. An elementwise kernel splits its loops after
//! the rows. The kernels just before a run join it as well as those after.
//! No pass may be wider than the widest reduction of the run, so its blocks
//! do no more per row than the kernel of that reduction did. A kernel over
//! `[4, 128, 1024]` does not join the sums of 4 rows of 128 values, which
//! would run it on 4 blocks.
//!
//! The rows of the joined kernel run in any order. So two of its accesses
//! that touch the same bytes must reach the same bytes from each row and
//! none of another row's if one of them is a store. Each element then goes
//! through the same operations in the same order as before. Each reduction
//! keeps the threads of its block. It adds in the same order and the step
//! gets the same bits.

use crate::group::join;
use crate::{Launch, kernel, launch};
use frugl_sched::{Access, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Pass};

/// A kernel in row form and the threads of its block if it has reductions.
type Part = (Kernel, Option<usize>);

/// `p` with each run of kernels over the same rows joined into one.
pub fn rows(p: &KernelProgram, addr: &[u64]) -> KernelProgram {
    let mut out: Vec<Kernel> = Vec::new();
    // The run that the last kernels are and its rows.
    let mut run: Option<(Vec<usize>, Part)> = None;
    for k in &p.kernels {
        if let Some((rows, g)) = &mut run
            && let Some(both) = over(p, addr, k, rows).and_then(|part| joined(p, addr, g, &part))
        {
            *g = both;
            continue;
        }
        out.extend(run.take().map(|(_, g)| g.0));
        let Some((rows, mut g)) = start(p, addr, k) else {
            out.push(k.clone());
            continue;
        };
        while let Some(both) = (out.last())
            .and_then(|b| over(p, addr, b, &rows))
            .and_then(|before| joined(p, addr, &before, &g))
        {
            out.pop();
            g = both;
        }
        run = Some((rows, g));
    }
    out.extend(run.map(|(_, g)| g.0));
    KernelProgram {
        kernels: out,
        ..p.clone()
    }
}

/// The rows of `k` and `k` in row form, if a run can start at it.
fn start(p: &KernelProgram, addr: &[u64], k: &Kernel) -> Option<(Vec<usize>, Part)> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let part = over(p, addr, k, &l.outer)?;
    let rows: usize = l.outer.iter().product();
    (part.1.is_some() && rows > 1).then(|| (l.outer.clone(), part))
}

/// `k` with `rows` as its outer loops, if it can join a run over `rows`.
fn over(p: &KernelProgram, addr: &[u64], k: &Kernel, rows: &[usize]) -> Option<Part> {
    let KernelBody::Loop(l) = &k.body else {
        return None;
    };
    let limited = l.passes.iter().any(|pass| pass.limit.is_some());
    if !l.parallel || l.ordered > 0 || limited || kernel::indexed(l) {
        return None;
    }
    let r = rows.len();
    let reduces = l.passes.iter().any(|pass| !pass.reductions.is_empty());
    let (passes, threads) = match launch(p, addr, l) {
        Launch::Rows { threads, .. } if reduces && l.outer == rows => {
            (l.passes.clone(), Some(threads))
        }
        _ if reduces => return None,
        _ if l.outer.starts_with(rows) => {
            let passes = l.passes.iter().map(|pass| Pass {
                inner: [&l.outer[r..], &pass.inner[..]].concat(),
                ..pass.clone()
            });
            (passes.collect(), None)
        }
        Launch::Elementwise => {
            let pass = &l.passes[0];
            let ext = [&l.outer[..], &pass.inner[..]].concat();
            if !ext.starts_with(rows) {
                return None;
            }
            let pass = Pass {
                inner: ext[r..].to_vec(),
                ..pass.clone()
            };
            (vec![pass], None)
        }
        _ => return None,
    };
    let body = LoopNest {
        outer: rows.to_vec(),
        parallel: true,
        ordered: 0,
        regs: l.regs.clone(),
        passes,
    };
    let k = Kernel {
        body: KernelBody::Loop(body),
        ..k.clone()
    };
    Some((k, threads))
}

/// Run `g` followed by `part`, if they run as one row kernel with the
/// threads both need, no pass is wider than its widest reduction and its
/// rows touch none of each other's bytes.
fn joined(p: &KernelProgram, addr: &[u64], g: &Part, part: &Part) -> Option<Part> {
    let both = join(p, addr, g, part)?;
    let KernelBody::Loop(l) = &both.0.body else {
        unreachable!("runs are loop kernels")
    };
    let width = |pass: &Pass| pass.inner.iter().product::<usize>();
    let reducing = l.passes.iter().filter(|pass| !pass.reductions.is_empty());
    let widest = reducing.map(width).max()?;
    let narrow = l.passes.iter().all(|pass| width(pass) <= widest);
    (narrow && independent(p, addr, l)).then_some(both)
}

/// True if no outer iteration of `l` touches bytes that another one
/// stores.
fn independent(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> bool {
    let accesses: Vec<(&Access, &Pass, bool)> = (l.passes.iter())
        .flat_map(|pass| {
            let loads = pass.insts.iter().filter_map(move |(_, i)| match i {
                Inst::Load(a) => Some((a, pass, false)),
                _ => None,
            });
            loads.chain(pass.stores.iter().map(move |s| (&s.access, pass, true)))
        })
        .collect();
    let bytes = |a: &Access| {
        let lo = addr[a.buf.index()];
        (lo, lo + p.buffer(a.buf).bytes())
    };
    accesses.iter().enumerate().all(|(i, &(a, pa, sa))| {
        accesses[i + 1..].iter().all(|&(b, pb, sb)| {
            let ((alo, ahi), (blo, bhi)) = (bytes(a), bytes(b));
            !(sa || sb) || ahi <= blo || bhi <= alo || apart(p, addr, l, (a, pa), (b, pb))
        })
    })
}

/// True if accesses `a` and `b`, each in its pass of `l`, reach bytes from
/// the same start in each row and no further than the next row starts.
fn apart(
    p: &KernelProgram,
    addr: &[u64],
    l: &LoopNest,
    a: (&Access, &Pass),
    b: (&Access, &Pass),
) -> bool {
    let r = l.outer.len();
    // The start of each row and the bytes from it that the access reaches.
    let reach = |(a, pass): (&Access, &Pass)| {
        let d = p.buffer(a.buf).dtype;
        if a.index.is_some() || d.is_quantized() {
            return None;
        }
        let (base, strides) = p.affine(addr, a);
        let inner = strides[r..].iter().zip(&pass.inner);
        let far: Option<usize> = inner
            .map(|(&s, &e)| usize::try_from(s).ok().map(|s| s * e.saturating_sub(1)))
            .sum();
        Some(((base, strides[..r].to_vec()), far? + d.size()))
    };
    let (Some((at, ra)), Some((bt, rb))) = (reach(a), reach(b)) else {
        return false;
    };
    if at != bt {
        return false;
    }
    // As `one_to_one` in lib.rs, for rows of `ra.max(rb)` bytes.
    let mut dims: Vec<(usize, usize)> = (at.1.iter().zip(&l.outer))
        .filter(|(_, e)| **e > 1)
        .map(|(s, e)| (s.unsigned_abs(), *e))
        .collect();
    dims.sort();
    let mut span = ra.max(rb) - 1;
    dims.iter().all(|&(s, e)| {
        let ok = s > span;
        span += s * (e - 1);
        ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_sched::RowLaunch;

    /// Two sums of rows that need other numbers of threads, with a kernel
    /// of wider rows between them and without.
    const SUMS: [&str; 2] = [
        "input a: f32[4,128]\ninput b: f32[4,128,1024]\ninput c: f32[4,700]\n\
         %a = input(a) : f32[4,128]\n%b = input(b) : f32[4,128,1024]\n\
         %c = input(c) : f32[4,700]\n%sa = reduce_sum(%a, axes=[1]) : f32[4]\n\
         %n = neg(%b) : f32[4,128,1024]\n%sc = reduce_sum(%c, axes=[1]) : f32[4]\n\
         output sa = %sa\noutput n = %n\noutput sc = %sc\n",
        "input a: f32[4,128]\ninput c: f32[4,700]\n%a = input(a) : f32[4,128]\n\
         %c = input(c) : f32[4,700]\n%sa = reduce_sum(%a, axes=[1]) : f32[4]\n\
         %sc = reduce_sum(%c, axes=[1]) : f32[4]\noutput sa = %sa\noutput sc = %sc\n",
    ];

    /// [`frugl_sched::rows`] joins the kernels of Metal by the same rules. If
    /// one of the two let rows run at once that touch each other's bytes, a
    /// step there would give wrong numbers. So both have to join the same
    /// kernels, also with buffers at places that a planner never picks, where
    /// rows overlap in part.
    #[test]
    fn joins_the_kernels_that_the_scheduler_joins() {
        let (mut joined, mut kept) = (0, 0);
        for src in [
            include_str!("../tests/graphs/norm.fgir"),
            include_str!("../tests/graphs/small_kernels.fgir"),
            SUMS[0],
            SUMS[1],
        ] {
            let g = frugl_ir::text::parse(src).unwrap();
            let p = frugl_sched::schedule_for(&g, frugl_sched::Target::Cuda).unwrap();
            let mut x = 1u64;
            // Buffers far apart, some rows apart and less than a row apart.
            for (spread, unit) in [(1 << 20, 160), (4, 160), (2, 4), (4, 40)].repeat(50) {
                let mut near = |n: u64| {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (x >> 33) % n
                };
                let addr: Vec<u64> = (p.buffers.iter())
                    .map(|_| (near(p.buffers.len() as u64) << 24) + near(spread) * unit)
                    .collect();
                let ours = rows(&p, &addr);
                let shared = frugl_sched::rows(&p, &addr, |k| match &k.body {
                    KernelBody::Loop(l) => match launch(&p, &addr, l) {
                        Launch::Rows { threads, .. } => RowLaunch::Rows { threads },
                        Launch::Elementwise => RowLaunch::Elementwise,
                        _ => RowLaunch::Other,
                    },
                    _ => RowLaunch::Other,
                });
                assert_eq!(ours, shared, "buffers at {addr:?}");
                match ours.kernels.len() < p.kernels.len() {
                    true => joined += 1,
                    false => kept += 1,
                }
            }
        }
        assert!(joined > 50 && kept > 50, "{joined} joined, {kept} not");
    }
}
