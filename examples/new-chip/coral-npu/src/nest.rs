//! Loop kernels before they get code: the loops of a kernel in the order that
//! needs the fewest instructions, and the one that becomes a vector.

use frugl_sched::{Access, Inst, KernelProgram, LoopNest, Pass, Reg, one_to_one};

/// A pass whose accesses are in bytes. All strides are those of the outer
/// loops of its group, then those of its own.
#[derive(Clone)]
pub struct Part {
    pub inner: Vec<usize>,
    pub pass: Pass,
    /// Sums of loop indices: `Inst::Index(k)` is `lins[k]` here.
    pub lins: Vec<Vec<isize>>,
    /// Whether its iterations can run in any order.
    any: bool,
}

/// Passes that share outer loops.
#[derive(Clone)]
pub struct Group {
    pub outer: Vec<usize>,
    /// Whether the iterations of the outer loops are independent.
    pub free: bool,
    pub parts: Vec<Part>,
}

/// Which loop runs as a vector. It is always the last one of its list.
#[derive(Clone, PartialEq, Debug)]
pub enum Mode {
    /// The last inner loop of each part that is set.
    Inner(Vec<bool>),
    /// The last outer loop.
    Outer,
}

impl Part {
    fn strides(&mut self, mut f: impl FnMut(&mut Vec<isize>)) {
        self.lins.iter_mut().for_each(&mut f);
        self.pass.accesses_mut().for_each(|a| f(&mut a.strides));
        for (_, i) in &mut self.pass.insts {
            if let Inst::Random { strides, .. } = i {
                f(strides);
            }
        }
    }

    fn all(&self, f: impl Fn(&[isize]) -> bool) -> bool {
        self.lins.iter().all(|s| f(s))
            && self.pass.accesses().all(|a| f(&a.strides))
            && self.pass.insts.iter().all(|(_, i)| match i {
                Inst::Random { strides, .. } => f(strides),
                _ => true,
            })
    }

    /// Whether loop `l` changes the value of register `r` of this pass.
    fn varies(&self, r: Reg, l: usize) -> bool {
        let find = |r: Reg| self.pass.insts.iter().find(|(x, _)| *x == r);
        match find(r).map(|(_, i)| i) {
            Some(Inst::Load(a)) => {
                a.strides[l] != 0 || a.index.as_ref().is_some_and(|x| self.varies(x.reg, l))
            }
            Some(Inst::Const(_)) | None => false,
            _ => true,
        }
    }
}

/// The bytes from the first to past the last one that an access can reach.
pub fn range(p: &KernelProgram, addr: &[u64], a: &Access, loops: &[usize]) -> (i64, i64) {
    let b = p.buffer(a.buf);
    let start = addr[a.buf.index()] as i64;
    if a.index.is_some() {
        return (start, start + b.bytes() as i64);
    }
    let (base, strides) = p.affine(addr, a);
    let (mut lo, mut hi) = (base as i64, base as i64 + b.dtype.size() as i64);
    for (s, e) in strides.iter().zip(loops) {
        let far = *s as i64 * (*e as i64 - 1);
        (lo, hi) = (lo + far.min(0), hi + far.max(0));
    }
    (lo, hi)
}

/// Whether some `d[i]` with |d[i]| < e[i] have a sum of d[i] * s[i] less than
/// `size` from `x`.
fn reaches(x: i64, size: i64, dims: &[(i64, i64)]) -> bool {
    let Some(&(s, e)) = dims.first() else {
        return x.abs() < size;
    };
    let rest: i64 = dims[1..].iter().map(|&(s, e)| s * (e - 1)).sum();
    ((-(e - 1)).max((x - rest - size) / s - 1)..=(e - 1).min((x + rest + size) / s + 1))
        .any(|d| reaches(x - d * s, size, &dims[1..]))
}

/// Whether the iterations of the loops from `from` on can run in any order.
/// The loops before stay as they are.
fn any_order(p: &KernelProgram, addr: &[u64], part: &Part, loops: &[usize], from: usize) -> bool {
    let overlap = |a: &Access, b: &Access| {
        let (a, b) = (range(p, addr, a, loops), range(p, addr, b, loops));
        a.0 < b.1 && b.0 < a.1
    };
    // Whether two accesses can meet in two different iterations.
    let meet = |a: &Access, b: &Access| {
        if !overlap(a, b) {
            return false;
        }
        let ((x, s), (y, t)) = (p.affine(addr, a), p.affine(addr, b));
        if a.index != b.index || s != t {
            return true;
        }
        let mut dims: Vec<(i64, i64)> = (s.iter().zip(loops).skip(from))
            .map(|(s, e)| (s.unsigned_abs() as i64, *e as i64))
            .filter(|d| d.0 != 0)
            .collect();
        dims.sort_by(|a, b| b.cmp(a));
        x != y && reaches((y - x) as i64, p.buffer(a.buf).dtype.size() as i64, &dims)
    };
    let stores: Vec<&Access> = part.pass.stores.iter().map(|s| &s.access).collect();
    let steady = |a: &Access| {
        (a.index.as_ref()).is_none_or(|i| (from..loops.len()).all(|l| !part.varies(i.reg, l)))
    };
    stores.iter().enumerate().all(|(i, a)| {
        steady(a)
            && one_to_one(&a.strides[from..], &loops[from..])
            && stores[..i].iter().all(|b| !meet(a, b))
            && part.pass.insts.iter().all(|(_, inst)| match inst {
                Inst::Load(b) => steady(b) && !meet(a, b) || !overlap(a, b),
                _ => true,
            })
    })
}

/// About how many instructions a part takes per iteration, or with `n` and
/// the vector loop `l` per vector of `n` elements.
fn weight(part: &Part, vector: Option<(usize, usize)>) -> f64 {
    let mut sum = 0.0;
    for (_, i) in &part.pass.insts {
        sum += match i {
            Inst::Const(_) => 0.0,
            Inst::Unary(op, _) if !matches!(op.name(), "neg" | "abs" | "sqrt") => 20.0,
            Inst::Random { .. } => 40.0,
            Inst::Load(_) => 0.0,
            _ => 1.0,
        };
    }
    for a in part.pass.accesses() {
        let index = |l| a.index.as_ref().is_some_and(|i| part.varies(i.reg, l));
        sum += match vector {
            None => 1.5,
            Some((l, n)) if index(l) => 3.0 + n as f64 / 4.0,
            Some((l, _)) if a.strides[l] == 0 => 0.3,
            Some((l, n)) if a.strides[l] == 1 => 1.5 + n as f64 / 32.0,
            Some((_, n)) => 1.5 + n as f64 / 8.0,
        };
    }
    sum + 2.0 * part.pass.reductions.len() as f64
}

/// The passes of `l` in groups, each with its loops in the best order.
pub fn groups(p: &KernelProgram, addr: &[u64], l: &LoopNest) -> Vec<(Group, Mode)> {
    let one = l.outer.iter().product::<usize>() == 1;
    let free = one || l.parallel && l.ordered == 0;
    let mut groups: Vec<Vec<Part>> = Vec::new();
    // The first pass whose reductions the passes from here on read.
    for (at, pass) in l.passes.iter().enumerate() {
        let mut lins = Vec::new();
        let mut pass = pass.clone();
        for (_, i) in &mut pass.insts {
            if let Inst::Index(k) = i {
                let mut s = vec![0; l.outer.len() + pass.inner.len()];
                s[*k] = 1;
                lins.push(s);
                *i = Inst::Index(lins.len() - 1);
            }
        }
        let first = match free {
            true => (0..at).find(|&q| reads(&pass, &l.passes[q])).unwrap_or(at),
            false => 0,
        };
        let part = Part {
            inner: pass.inner.clone(),
            pass,
            lins,
            any: false,
        };
        let mut group = vec![part];
        let mut start = at;
        while start > first {
            let mut before = groups.pop().unwrap();
            start -= before.len();
            before.append(&mut group);
            group = before;
        }
        groups.push(group);
    }
    let groups = groups.into_iter().map(|parts| {
        let mut g = Group {
            outer: l.outer.clone(),
            free,
            parts,
        };
        g.tidy();
        order(p, addr, g)
    });
    groups.collect()
}

/// Whether `pass` reads a reduction of `before`.
fn reads(pass: &Pass, before: &Pass) -> bool {
    let acc = |r: &Reg| before.reductions.iter().any(|x| x.acc == *r);
    pass.insts.iter().any(|(_, i)| match i {
        Inst::Load(a) => a.index.as_ref().is_some_and(|x| acc(&x.reg)),
        Inst::Const(_) | Inst::Index(_) => false,
        Inst::Unary(_, a) | Inst::Cast(a) => acc(a),
        Inst::Binary(_, a, b) => acc(a) || acc(b),
        Inst::Select(a, b, c) => acc(a) || acc(b) || acc(c),
        Inst::Random { run, step, .. } => acc(run) || acc(step),
    }) || pass.reductions.iter().any(|r| acc(&r.value))
        || (pass.stores.iter())
            .any(|s| acc(&s.value) || s.access.index.as_ref().is_some_and(|x| acc(&x.reg)))
}

impl Group {
    /// Drops the loops that run once and joins two loops where every access
    /// goes on from the end of the inner one.
    fn tidy(&mut self) {
        let k = self.outer.len();
        for l in (0..k).rev() {
            let e = self.outer[l];
            if e == 1
                || l + 1 < self.outer.len() && {
                    let n = self.outer[l + 1] as isize;
                    self.parts.iter().all(|p| p.all(|s| s[l] == s[l + 1] * n))
                }
            {
                self.parts
                    .iter_mut()
                    .for_each(|p| p.strides(|s| _ = s.remove(l)));
                self.outer.remove(l);
                if e != 1 {
                    self.outer[l] *= e;
                }
            }
        }
        let k = self.outer.len();
        for p in &mut self.parts {
            p.join(k);
        }
    }

    /// Moves outer loop `l` to be the last one.
    fn last_outer(&mut self, l: usize) {
        let k = self.outer.len();
        let e = self.outer.remove(l);
        self.outer.push(e);
        for p in &mut self.parts {
            p.strides(|s| s[l..k].rotate_left(1));
        }
    }
}

impl Part {
    fn join(&mut self, k: usize) {
        for l in (0..self.inner.len()).rev() {
            let e = self.inner[l];
            let next = self.inner.get(l + 1).map(|n| *n as isize);
            let on = next.is_some_and(|n| self.all(|s| s[k + l] == s[k + l + 1] * n));
            if e == 1 || on {
                self.strides(|s| _ = s.remove(k + l));
                self.inner.remove(l);
                if e != 1 {
                    self.inner[l] *= e;
                }
            }
        }
    }

    /// Makes inner loop `l` the last one, after `k` outer loops.
    fn last(&mut self, k: usize, l: usize) {
        let e = self.inner.remove(l);
        self.inner.push(e);
        self.strides(|s| s[k + l..].rotate_left(1));
    }
}

fn order(p: &KernelProgram, addr: &[u64], mut g: Group) -> (Group, Mode) {
    let product = |e: &[usize]| e.iter().product::<usize>() as f64;
    let strips = |n: usize| n.div_ceil(32) as f64;
    // The outer loops of one pass alone are loops like its own.
    let lone = g.free && g.parts.len() == 1;
    let own = g.outer.len();
    if lone {
        let outer = std::mem::take(&mut g.outer);
        let part = &mut g.parts[0];
        part.inner.splice(0..0, outer);
    }
    let k = g.outer.len();
    let mut vector = Vec::new();
    let mut inner_cost = 0.0;
    for part in &mut g.parts {
        let loops = [&g.outer[..], &part.inner].concat();
        let from = if lone { own } else { k };
        let any = any_order(p, addr, part, &loops, from);
        let total = product(&part.inner);
        let mut best = (total * (weight(part, None) + 1.0), None);
        for l in 0..part.inner.len() {
            let n = part.inner[l];
            if !(any || lone && l < own) {
                continue;
            }
            let runs = total / n as f64;
            let cost = runs * (strips(n) * weight(part, Some((k + l, n.min(32)))) + 2.0);
            if cost <= best.0 {
                best = (cost, Some(l));
            }
        }
        part.any = any;
        inner_cost += best.0;
        vector.push(best.1);
    }
    if g.free && !lone {
        let all = product(&g.outer);
        let mut best = (all * inner_cost, None);
        for (l, &n) in g.outer.iter().enumerate() {
            let body: f64 = (g.parts.iter())
                .map(|q| product(&q.inner) * (weight(q, Some((l, n.min(32)))) + 1.0))
                .sum();
            let cost = all / n as f64 * strips(n) * body;
            if cost < best.0 {
                best = (cost, Some(l));
            }
        }
        if let Some(l) = best.1 {
            g.last_outer(l);
            return (g, Mode::Outer);
        }
    }
    for (part, l) in g.parts.iter_mut().zip(&vector) {
        if let Some(l) = *l {
            part.last(k, l);
            if part.any {
                part.join(k);
            }
        }
    }
    (g, Mode::Inner(vector.iter().map(|v| v.is_some()).collect()))
}
