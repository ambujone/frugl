//! Joining of kernels over the same rows into one kernel with a group of
//! threads per row, so that a GPU step launches fewer kernels.
//!
//! An RMS norm sums the squares of each row in one kernel, takes the
//! reciprocal square root of the mean in a second and scales the row by it
//! in a third. Its gradient takes four more. Each kernel reads what the one
//! before it stored for the same row. They can instead be the passes of one
//! row kernel (see [`RowLaunch::Rows`]). Its threads wait for each other
//! between passes so that each pass sees what the passes before it stored.
//!
//! A run starts at a row kernel with reductions over more than one row:
//! its outer loops are the rows. A run over one row is left to the
//! backend's `group.rs`.
//! A kernel joins a run if its loops start with the rows. One with
//! reductions has to have just the rows as its outer loops. One without
//! has to be parallel or elementwise. A parallel kernel moves its outer
//! loops after the rows into each of its passes, which keeps what it
//! computes as in `group.rs`. An elementwise kernel splits its loops after
//! the rows. The kernels just before a run join it as well as those after.
//! No pass may be wider than the widest reduction of the run, so its groups
//! do no more per row than the kernel of that reduction did. A kernel over
//! `[4, 128, 1024]` does not join the sums of 4 rows of 128 values, which
//! would run it on 4 groups.
//!
//! The rows of the joined kernel run in any order. So two of its accesses
//! that touch the same bytes must reach the same bytes from each row and
//! none of another row's if one of them is a store. Each element then goes
//! through the same operations in the same order as before. Each reduction
//! keeps the threads of its group. It adds in the same order and the step
//! gets the same bits.

use crate::{Access, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Pass};
use std::sync::Arc;

/// How a backend runs a loop kernel, as far as [`rows`] asks.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RowLaunch {
    /// A group of `threads` threads per outer iteration, which split the
    /// inner iterations of each pass and wait for each other between passes.
    Rows { threads: usize },
    /// One thread per iteration of its only pass.
    Elementwise,
    /// Any other way.
    Other,
}

/// A kernel in row form and the threads of its group if it has reductions.
type Part = (Kernel, Option<usize>);

/// `p` with each run of kernels over the same rows joined into one, with
/// buffers at the arena offsets `addr`. `launch` is how the backend runs a
/// kernel with these loops.
pub fn rows(
    p: &KernelProgram,
    addr: &[u64],
    launch: impl Fn(&Kernel) -> RowLaunch,
) -> KernelProgram {
    let joiner = Joiner { p, addr, launch };
    let mut out: Vec<Arc<Kernel>> = Vec::new();
    // The run that the last kernels are and its rows.
    let mut run: Option<(Vec<usize>, Part)> = None;
    for k in &p.kernels {
        if let Some((rows, g)) = &mut run
            && let Some(both) = joiner.over(k, rows).and_then(|part| joiner.join(g, &part))
        {
            *g = both;
            continue;
        }
        out.extend(run.take().map(|(_, g)| Arc::new(g.0)));
        let Some((rows, mut g)) = joiner.start(k) else {
            out.push(k.clone());
            continue;
        };
        while let Some(both) = (out.last())
            .and_then(|b| joiner.over(b, &rows))
            .and_then(|before| joiner.join(&before, &g))
        {
            out.pop();
            g = both;
        }
        run = Some((rows, g));
    }
    out.extend(run.map(|(_, g)| Arc::new(g.0)));
    KernelProgram {
        kernels: out,
        ..p.clone()
    }
}

struct Joiner<'p, F> {
    p: &'p KernelProgram,
    addr: &'p [u64],
    launch: F,
}

impl<F: Fn(&Kernel) -> RowLaunch> Joiner<'_, F> {
    /// The rows of `k` and `k` in row form, if a run can start at it.
    fn start(&self, k: &Kernel) -> Option<(Vec<usize>, Part)> {
        let KernelBody::Loop(l) = &k.body else {
            return None;
        };
        let part = self.over(k, &l.outer)?;
        let rows: usize = l.outer.iter().product();
        (part.1.is_some() && rows > 1).then(|| (l.outer.clone(), part))
    }

    /// `k` with `rows` as its outer loops, if it can join a run over `rows`.
    fn over(&self, k: &Kernel, rows: &[usize]) -> Option<Part> {
        let KernelBody::Loop(l) = &k.body else {
            return None;
        };
        let limited = l.passes.iter().any(|pass| pass.limit.is_some());
        let indexed = (l.passes.iter().flat_map(Pass::accesses)).any(|a| a.index.is_some());
        if !l.parallel || l.ordered > 0 || limited || indexed {
            return None;
        }
        let r = rows.len();
        let reduces = l.passes.iter().any(|pass| !pass.reductions.is_empty());
        let (passes, threads) = match (self.launch)(k) {
            RowLaunch::Rows { threads } if reduces && l.outer == rows => {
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
            RowLaunch::Elementwise => {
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
    fn join(&self, (g, gt): &Part, (part, pt): &Part) -> Option<Part> {
        let (KernelBody::Loop(gl), KernelBody::Loop(pl)) = (&g.body, &part.body) else {
            unreachable!("runs are loop kernels")
        };
        let mut l = gl.clone();
        let base = l.regs.len() as u32;
        l.passes
            .extend(pl.passes.iter().map(|pass| pass.renumbered(base)));
        l.regs.extend(&pl.regs);
        let width = |pass: &Pass| pass.inner.iter().product::<usize>();
        let reducing = l.passes.iter().filter(|pass| !pass.reductions.is_empty());
        let widest = reducing.map(width).max()?;
        if l.passes.iter().any(|pass| width(pass) > widest) || !independent(self.p, self.addr, &l) {
            return None;
        }
        let k = Kernel {
            body: KernelBody::Loop(l),
            nodes: [&g.nodes[..], &part.nodes[..]].concat(),
            label: format!("{} + {}", g.label, part.label),
            origin: g.origin.clone(),
        };
        let RowLaunch::Rows { threads } = (self.launch)(&k) else {
            return None;
        };
        let same = [gt, pt].into_iter().flatten().all(|&t| t == threads);
        same.then(|| (k, gt.or(*pt)))
    }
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
    accesses.iter().enumerate().all(|(i, &(a, pa, sa))| {
        accesses[i + 1..].iter().all(|&(b, pb, sb)| {
            !(sa || sb) || !p.overlap(addr, a, b) || apart(p, addr, l, (a, pa), (b, pb))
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
    // As [`crate::one_to_one`], for rows of `ra.max(rb)` bytes.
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

    /// A kernel that stores rows joins one that reads rows after it only if
    /// each row reads the bytes of its own row. A step that joined others
    /// would give wrong numbers on a GPU.
    #[test]
    fn rows_join_only_if_they_stay_apart() {
        let g = frugl_ir::text::parse(
            "input x: f32[4,64]\ninput z: f32[4,64]\n%x = input(x) : f32[4,64]\n\
             %z = input(z) : f32[4,64]\n%y = neg(%x) : f32[4,64]\n\
             %s = reduce_sum(%z, axes=[1]) : f32[4]\noutput y = %y\noutput s = %s\n",
        )
        .unwrap();
        let p = crate::schedule_for(&g, crate::Target::Cuda).unwrap();
        assert_eq!(p.kernels.len(), 2);
        let at = |k: usize, store: bool| {
            let KernelBody::Loop(l) = &p.kernels[k].body else {
                panic!("not a loop")
            };
            let mut accesses = l.passes[0].accesses();
            let a = if store {
                accesses.last()
            } else {
                accesses.next()
            };
            a.unwrap().buf.index()
        };
        let (y, z) = (at(0, true), at(1, false));
        let kernels = |shift: u64| {
            let mut addr: Vec<u64> = (1..=p.buffers.len() as u64).map(|i| i << 20).collect();
            addr[y] = addr[z] + shift;
            let launch = |k: &Kernel| match &k.body {
                KernelBody::Loop(l) if l.passes.iter().any(|p| !p.reductions.is_empty()) => {
                    RowLaunch::Rows { threads: 32 }
                }
                _ => RowLaunch::Elementwise,
            };
            rows(&p, &addr, launch).kernels.len()
        };
        // The same bytes and bytes far away, then those of a value, of half a
        // row and of a whole row further.
        assert_eq!([0, 1 << 16].map(kernels), [1, 1]);
        assert_eq!([4, 128, 256].map(kernels), [2, 2, 2]);
    }
}
