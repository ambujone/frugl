//! Attention with a mask of its own as kernels that skip what the mask
//! hides, for [`Target::CudaF16`](crate::Target::CudaF16).
//!
//! A step that trains on `softmax(where(see, q @ k.T * c, -1e39))` stores the
//! scores, the weights and the gradients of both for each pair of a query and
//! a key, also for those that `see` hides. [`fuse_masked`] makes three
//! [`Masked`] kernels of the seven around them. Each takes the pairs in tiles
//! of [`SIDE`] by [`SIDE`], goes past the tiles that the mask empties and
//! keeps the scores in registers. That is how FlashAttention computes the
//! forward pass (Dao et al., <https://arxiv.org/abs/2205.14135>).
//!
//! With `L` the log of the sum of a query's exponentials, the weight of a pair
//! is `exp(s - L)`, so the backward pass computes it again from the query, the
//! key and `L`. The gradient of the score is the weight times `g . v - g . o`,
//! where `g` is the gradient of the output `o` of the query and `v` the value
//! of the key: the sum of `g . v` over the weights is `g . o`.
//!
//! The queries, keys and values are stored in f16, as the operands of the
//! large matmuls of this target are, so the results differ from those of the
//! kernels before by about what f16 rounds. Which tiles the mask empties is
//! found once for each mask, however many layers read it.

use crate::half::temp;
use crate::schedule::{Lb, access};
use crate::{
    Access, BufKind, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, LoopNest, Matrix,
    Pass, Reg,
};
use frugl_ir::{BinaryOp, DType, ReduceOp, UnaryOp};
use std::collections::HashMap;
use std::sync::Arc;

/// The queries and the keys of a tile.
pub const SIDE: usize = 64;

/// The widest queries, keys and values. The tiles of four of them have to fit
/// in the shared memory of a block of threads.
const WIDEST: usize = 64;

/// What a [`Masked`] kernel computes.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    /// Reads `[mask, tiles, q, k, v]` and writes the outputs and the logs
    /// `L`.
    Values,
    /// Reads `[mask, tiles, q, k, v, logs, o, g]` and writes the gradient of
    /// the queries and, for each of them, `g . o` and the scale of `g`.
    Queries,
    /// Reads `[mask, tiles, q, k, v, logs, sums, g]`, where `sums` is what
    /// [`Part::Queries`] wrote, and writes the gradients of the keys and of
    /// the values.
    Keys,
}

/// One of the three kernels of an attention of `batch` times `m` queries of
/// `k` values to `keys` keys. The values and outputs have `n`. The queries,
/// keys and values are in f16 with their rows one after another, and all else
/// but the mask is in f32.
#[derive(Clone, PartialEq, Debug)]
pub struct Masked {
    pub part: Part,
    pub batch: usize,
    pub m: usize,
    pub keys: usize,
    pub k: usize,
    pub n: usize,
    pub scale: f32,
    /// The loops whose iterations are the batches, in order, and how many
    /// matrices of the mask an iteration of each moves on.
    pub batches: Vec<(usize, usize)>,
    pub reads: Vec<Matrix>,
    /// Each matrix it writes and whether it adds to what is there.
    pub writes: Vec<(Matrix, bool)>,
}

/// The matrices, the rows and the columns of an operand of [`Masked`].
pub type Shape = [usize; 3];

impl Masked {
    /// The shape of each operand that it reads and of each that it writes.
    pub fn shapes(&self) -> (Vec<Shape>, Vec<Shape>) {
        let Masked {
            batch,
            m,
            keys,
            k,
            n,
            ..
        } = *self;
        let masks = 1 + self.batches.iter().map(|(n, s)| (n - 1) * s).sum::<usize>();
        let (queries, own, values) = ([batch, m, k], [batch, keys, k], [batch, keys, n]);
        let (out, logs, sums) = ([batch, m, n], [batch, m, 1], [batch, m, 2]);
        let tiles = [masks, m / SIDE, keys / SIDE];
        let mut reads = vec![[masks, m, keys], tiles, queries, own, values];
        match self.part {
            Part::Values => (reads, vec![out, logs]),
            Part::Queries => {
                reads.extend([logs, out, out]);
                (reads, vec![queries, sums])
            }
            Part::Keys => {
                reads.extend([logs, sums, out]);
                (reads, vec![own, values])
            }
        }
    }
}

/// Matrices of `rows` rows of `cols` values that fill buffer `buf`.
fn full(buf: BufferId, dtype: DType, rows: usize, cols: usize) -> Matrix {
    Matrix {
        buf,
        dtype,
        offset: 0,
        ld: cols,
        batch_stride: rows * cols,
    }
}

/// Whether `m` holds the rows of `shape` one after another.
fn dense(m: &Matrix, [batch, rows, cols]: Shape) -> bool {
    (m.offset, m.ld) == (0, cols) && (batch == 1 || m.batch_stride == rows * cols)
}

/// An attention in the kernels of a program.
struct Found {
    /// The scores, the softmax and the outputs.
    forward: [usize; 3],
    /// The kernels of the gradients of the weights, the values, the scores,
    /// the queries and the keys.
    backward: Option<[usize; 5]>,
    /// The kernel of these in whose place the backward pass runs.
    at: usize,
    /// The scores, the weights and their gradients, which nothing computes
    /// any more, and copies that the backward pass made again.
    gone: Vec<BufferId>,
    /// The kernels that made those copies.
    copies: Vec<usize>,
    /// The kernel of the outputs, without the tiles and the logs. Its queries,
    /// keys and values are still in f32.
    of: Masked,
    /// The gradient of the outputs.
    g: Option<Matrix>,
    /// The gradients of the queries, the keys and the values.
    grads: Vec<(Matrix, bool)>,
}

impl Found {
    fn owns(&self, k: usize) -> bool {
        self.forward.contains(&k) || self.backward.is_some_and(|b| b.contains(&k))
    }
}

/// The kernels that read and that write each buffer, in order.
struct Uses {
    readers: Vec<Vec<usize>>,
    writers: Vec<Vec<usize>>,
}

impl Uses {
    fn of(p: &KernelProgram) -> Uses {
        let mut u = Uses {
            readers: vec![Vec::new(); p.buffers.len()],
            writers: vec![Vec::new(); p.buffers.len()],
        };
        for (i, k) in p.kernels.iter().enumerate() {
            k.reads().iter().for_each(|b| u.readers[b.index()].push(i));
            k.writes().iter().for_each(|b| u.writers[b.index()].push(i));
        }
        u
    }

    /// The one kernel that writes `b`.
    fn maker(&self, b: BufferId) -> Option<usize> {
        match self.writers[b.index()][..] {
            [w] => Some(w),
            _ => None,
        }
    }
}

/// Makes [`Masked`] kernels of each attention of `p` that can have them.
pub(crate) fn fuse_masked(p: &mut KernelProgram) {
    let uses = Uses::of(p);
    let mut all: Vec<Found> = (0..p.kernels.len())
        .filter_map(|i| found(p, &uses, i))
        .collect();
    // A backward pass runs in the place of its last kernel or, where something
    // reads a gradient before that, of its first.
    while let Some(i) = all.iter().position(|f| !fits(&uses, &all, f)) {
        let first = all[i].backward.into_iter().flatten().min();
        match first.filter(|&first| first < all[i].at) {
            Some(first) => all[i].at = first,
            None => drop(all.remove(i)),
        }
    }
    // The kernels that run right after each kernel, or first.
    let mut after: HashMap<Option<usize>, Vec<Kernel>> = HashMap::new();
    let mut gone = vec![false; p.kernels.len()];
    let mut own = vec![false; p.kernels.len()];
    for f in &all {
        let of = [&f.forward[..], f.backward.as_ref().map_or(&[], |b| b)].concat();
        of.iter().for_each(|&i| own[i] = true);
        of.iter().chain(&f.copies).for_each(|&i| gone[i] = true);
    }
    let mut tiles: HashMap<(BufferId, usize, usize), BufferId> = HashMap::new();
    let mut halves: Vec<(Matrix, Shape, Matrix)> = Vec::new();
    for mut f in all {
        f.gone.iter().for_each(|b| p.buffers[b.index()].elems = 0);
        let (shapes, _) = f.of.shapes();
        for (m, &shape) in f.of.reads[1..].iter_mut().zip(&shapes[2..]) {
            if let Some((.., half)) = halves.iter().find(|h| (&h.0, h.1) == (&*m, shape)) {
                *m = half.clone();
                continue;
            }
            let maker = *uses.writers[m.buf.index()].last().expect("a temp");
            let alone = uses.readers[m.buf.index()].iter().all(|&r| own[r]);
            let half = match alone && dense(m, shape) && whole_in(p, m.buf, maker) {
                true => {
                    store_half(p, m.buf, maker);
                    m.buf
                }
                false => {
                    let (half, k) = copy(p, m, shape);
                    after.entry(Some(maker)).or_default().push(k);
                    half
                }
            };
            let half = full(half, DType::F16, shape[1], shape[2]);
            halves.push((std::mem::replace(m, half.clone()), shape, half));
        }
        let mask = f.of.reads[0].buf;
        let (m, keys) = (f.of.m, f.of.keys);
        let tiles = *tiles.entry((mask, m, keys)).or_insert_with(|| {
            let (tiles, k) = tiles_of(p, mask, m, keys);
            let at = uses.writers[mask.index()].last().copied();
            after.entry(at).or_default().push(k);
            tiles
        });
        let tiles = full(tiles, DType::F32, m / SIDE, keys / SIDE);
        f.of.reads.insert(1, tiles);
        let [_, _, last] = f.forward;
        let origin = p.kernels[last].origin.clone();
        let rows = f.of.batch * m;
        let o = f.of.writes[0].clone();
        let name = p.buffer(o.0.buf).name.clone();
        let logs = temp(p, format!("logs of {name}"), DType::F32, rows, &origin);
        let logs = full(logs, DType::F32, m, 1);
        let values = [o.clone(), (logs.clone(), false)];
        let k = kernel(p, &f.of, Part::Values, &[], &values, &f.forward);
        after.entry(Some(last)).or_default().push(k);
        let (Some(g), Some(from)) = (f.g.take(), f.backward) else {
            continue;
        };
        let origin = p.kernels[f.at].origin.clone();
        let sums = temp(p, format!("sums of {name}"), DType::F32, 2 * rows, &origin);
        let sums = full(sums, DType::F32, m, 2);
        let [dq, dk, dv] = &f.grads[..] else {
            unreachable!("a backward pass has three")
        };
        let queries = [logs.clone(), o.0, g.clone()];
        let writes = [dq.clone(), (sums.clone(), false)];
        let queries = kernel(p, &f.of, Part::Queries, &queries, &writes, &from);
        let writes = [dk.clone(), dv.clone()];
        let keys = kernel(p, &f.of, Part::Keys, &[logs, sums, g], &writes, &from);
        let more = after.entry(Some(f.at)).or_default();
        more.extend([queries, keys]);
    }
    if after.is_empty() {
        return;
    }
    let mut kernels: Vec<Arc<Kernel>> = Vec::new();
    let mut new = |at| {
        after
            .remove(&at)
            .unwrap_or_default()
            .into_iter()
            .map(Arc::new)
    };
    kernels.extend(new(None));
    for (i, k) in p.kernels.iter().enumerate() {
        kernels.extend((!gone[i]).then(|| k.clone()));
        kernels.extend(new(Some(i)));
    }
    p.kernels = kernels;
}

/// Whether kernel `k` is a loop that alone writes all of `b`, which it does
/// not read.
fn whole_in(p: &KernelProgram, b: BufferId, k: usize) -> bool {
    let KernelBody::Loop(l) = &p.kernels[k].body else {
        return false;
    };
    let mut stores = l.passes.iter().flat_map(|pass| &pass.stores);
    let writers = p.kernels.iter().filter(|k| k.writes().contains(&b));
    stores.all(|s| s.access.buf != b || !s.accumulate && s.access.index.is_none())
        && !p.kernels[k].reads().contains(&b)
        && writers.count() == 1
}

/// Makes loop `k` store `b` in f16.
fn store_half(p: &mut KernelProgram, b: BufferId, k: usize) {
    p.buffers[b.index()].dtype = DType::F16;
    if let KernelBody::Loop(l) = &mut p.kernel_mut(k).body {
        let stores = l.passes.iter_mut().flat_map(|pass| &mut pass.stores);
        let own = stores.filter(|s| s.access.buf == b);
        own.for_each(|s| s.checked = true);
    }
}

/// A buffer for the rows of `m` in f16 and the kernel that copies them.
fn copy(p: &mut KernelProgram, m: &Matrix, shape: Shape) -> (BufferId, Kernel) {
    let from = p.buffer(m.buf);
    let (name, origin) = (format!("{} in f16", from.name), from.origin.clone());
    let to = temp(p, name, DType::F16, shape.iter().product(), &origin);
    let mut lb = Lb::default();
    lb.pass(vec![]);
    let strides = [m.batch_stride, m.ld, 1].map(|s| s as isize).to_vec();
    let x = lb.def(
        DType::F32,
        Inst::Load(access(m.buf, m.offset as isize, strides)),
    );
    let strides = [shape[1] * shape[2], shape[2], 1].map(|s| s as isize);
    lb.store(access(to, 0, strides.to_vec()), x, false);
    let store = lb.cur().stores.last_mut().expect("the one above");
    store.checked = true;
    let k = Kernel {
        body: KernelBody::Loop(lb.finish(shape.to_vec(), true)),
        label: format!("copy f32{shape:?} in f16 for attention"),
        origin,
        nodes: Vec::new(),
    };
    (to, k)
}

/// The kernel of `part` of the attention `of`, which reads `more` buffers and
/// stands in for the kernels `from`.
fn kernel(
    p: &KernelProgram,
    of: &Masked,
    part: Part,
    more: &[Matrix],
    writes: &[(Matrix, bool)],
    from: &[usize],
) -> Kernel {
    let what = match part {
        Part::Values => "attention",
        Part::Queries => "gradient of queries",
        Part::Keys => "gradient of keys and values",
    };
    Kernel {
        label: format!("{what} f32[{},{},{}] by tiles", of.batch, of.m, of.n),
        origin: p.kernels[from[0]].origin.clone(),
        // The nodes go to the first kernel that computes one of them.
        nodes: match part {
            Part::Keys => Vec::new(),
            _ => (from.iter())
                .flat_map(|&i| p.kernels[i].nodes.iter().copied())
                .collect(),
        },
        body: KernelBody::Masked(Masked {
            part,
            reads: [&of.reads, more].concat(),
            writes: writes.to_vec(),
            ..of.clone()
        }),
    }
}

/// Whether the backward pass of `f`, one of `all`, can run as one: each value
/// of a gradient is then written and read in the order in which it was.
fn fits(uses: &Uses, all: &[Found], f: &Found) -> bool {
    let Some([_, dv, _, dq, dk]) = f.backward else {
        return true;
    };
    // Where the kernel that takes the place of each one runs.
    let place = |k: usize| {
        let of = all
            .iter()
            .find(|f| f.backward.is_some_and(|b| b.contains(&k)));
        of.map_or(k, |f| f.at)
    };
    f.grads.iter().zip([dq, dk, dv]).all(|((m, _), own)| {
        let all = [&uses.writers, &uses.readers].map(|u| &u[m.buf.index()]);
        let mut others = all.into_iter().flatten().filter(|&&k| k != own);
        others.all(|&k| f.owns(k) || (k < own) == (place(k) < f.at))
    })
}

/// The kernel that finds which tiles of the bools `mask` keep any pair, and
/// the buffer in which it stores 1 for these and 0 for the others.
fn tiles_of(p: &mut KernelProgram, mask: BufferId, m: usize, keys: usize) -> (BufferId, Kernel) {
    let crate::Buffer {
        name,
        elems,
        origin,
        ..
    } = p.buffer(mask).clone();
    let outer = vec![elems / (m * keys), m / SIDE, keys / SIDE];
    let count = outer.iter().product();
    let name = format!("tiles of {name}");
    let tiles = temp(p, name.clone(), DType::F32, count, &origin);
    let row = (keys / SIDE) as isize;
    let of = [(m * keys) as isize, (SIDE * keys) as isize, SIDE as isize];
    let strides = [&of[..], &[keys as isize, 1]].concat();
    let mut lb = Lb::default();
    lb.pass(vec![SIDE, SIDE]);
    let keep = lb.def(DType::Bool, Inst::Load(access(mask, 0, strides)));
    let [one, none] = [1.0, 0.0].map(|c| lb.def(DType::F32, Inst::Const(c)));
    let x = lb.def(DType::F32, Inst::Select(keep, one, none));
    let any = lb.reduce(ReduceOp::Max, x);
    lb.pass(vec![]);
    let to = access(tiles, 0, vec![(m / SIDE) as isize * row, row, 1]);
    lb.store(to, any, false);
    let k = Kernel {
        body: KernelBody::Loop(lb.finish(outer, true)),
        label: name,
        origin,
        nodes: Vec::new(),
    };
    (tiles, k)
}

/// The attention whose outputs kernel `last` computes.
fn found(p: &KernelProgram, uses: &Uses, last: usize) -> Option<Found> {
    let of = plain(p, last, [false, false])?;
    let Gemm { batch, m, n, .. } = *of;
    let (keys, weights) = (of.k, of.a.buf);
    let softmax = uses.maker(weights)?;
    let KernelBody::Loop(l) = &p.kernels[softmax].body else {
        return None;
    };
    let s = Softmax::of(p, l, weights)?;
    let scores = uses.maker(s.scores)?;
    let g = plain(p, scores, [false, true])?;
    let k = g.k;
    let whole = |x: usize| x.is_multiple_of(SIDE) && x > 0;
    let narrow = |x: usize| x.is_multiple_of(8) && x <= WIDEST;
    let sizes = (whole(m) && whole(keys) && narrow(k) && narrow(n))
        && (g.batch, g.m, g.n) == (batch, m, keys)
        && l.outer.last() == Some(&m)
        && l.outer.iter().product::<usize>() == batch * m;
    let dead = |b: BufferId| {
        p.buffer(b).kind == BufKind::Temp && p.outputs.iter().all(|(_, out)| *out != b)
    };
    let ok = sizes
        && scores < softmax
        && softmax < last
        && !adds(of)
        && !adds(g)
        && uses.readers[s.scores.index()] == [softmax]
        && dense(&g.c, [batch, m, keys])
        && dense(&of.a, [batch, m, keys])
        && [s.scores, weights].into_iter().all(dead)
        && [(&g.a, scores), (&g.b, scores), (&of.b, last)]
            .iter()
            .all(|(x, by)| {
                let writers = &uses.writers[x.buf.index()];
                dead(x.buf) && !writers.is_empty() && writers.iter().all(|w| w < by)
            });
    if !ok {
        return None;
    }
    let mut f = Found {
        forward: [scores, softmax, last],
        backward: None,
        at: last,
        gone: vec![s.scores, weights],
        copies: Vec::new(),
        of: Masked {
            part: Part::Values,
            batch,
            m,
            keys,
            k,
            n,
            scale: s.scale.unwrap_or(1.0) as f32,
            batches: batches(l, &s.mask, m, keys)?,
            reads: vec![
                full(s.mask.buf, DType::Bool, m, keys),
                g.a.clone(),
                g.b.clone(),
                of.b.clone(),
            ],
            writes: vec![(of.c.clone(), false)],
        },
        g: None,
        grads: Vec::new(),
    };
    let rest = uses.readers[weights.index()].iter();
    let rest: Vec<usize> = rest
        .copied()
        .filter(|&r| r != softmax && r != last)
        .collect();
    // Any other reader still needs the weights, so the attention stays dense.
    let (x, y) = match rest[..] {
        [] => return Some(f),
        [x, y] => (x, y),
        _ => return None,
    };
    // The gradients of the values and of the scores, in either order.
    let is_loop = |i: usize| matches!(p.kernels[i].body, KernelBody::Loop(_));
    let (values, slopes) = if is_loop(x) { (y, x) } else { (x, y) };
    let dv = plain(p, values, [true, false])?;
    let KernelBody::Loop(l) = &p.kernels[slopes].body else {
        return None;
    };
    let (to_weights, to_scores, scale) = s.gradient(p, l, weights)?;
    // A GEMM may multiply by the scale.
    let left = f.of.scale / scale;
    let by_weights = uses.maker(to_weights)?;
    let dw = plain(p, by_weights, [false, true])?;
    uses.maker(to_scores).filter(|&w| w == slopes)?;
    let (mut dq, mut dk) = (None, None);
    for &r in &uses.readers[to_scores.index()] {
        match times(p, r, [false, false], left) {
            Some(g) => dq = Some((r, g)),
            None => dk = Some((r, times(p, r, [true, false], left)?)),
        }
    }
    let ((queries, dq), (own, dk)) = (dq?, dk?);
    let grad = &dw.a;
    f.backward = Some([by_weights, values, slopes, queries, own]);
    let first = *f.backward.iter().flatten().min()?;
    f.at = *f.backward.iter().flatten().max()?;
    let size = |g: &Gemm| (g.batch, g.m, g.n, g.k);
    let ok = (size(dv), dv.a.buf) == ((batch, keys, n, m), weights)
        && (size(dw), dw.c.buf) == ((batch, m, keys, n), to_weights)
        && (size(dq), dq.a.buf) == ((batch, m, k, keys), to_scores)
        && (size(dk), dk.a.buf) == ((batch, keys, k, m), to_scores)
        && dense(&dw.c, [batch, m, keys])
        && uses.readers[to_scores.index()].len() == 2
        && uses.readers[to_weights.index()] == [slopes]
        && !adds(dw)
        && [to_weights, to_scores].into_iter().all(dead)
        && (uses.writers[grad.buf.index()].iter()).all(|&w| w < first)
        // The backward pass reads the outputs again, so nothing may add to them.
        && uses.writers[f.of.writes[0].0.buf.index()] == [last]
        && last < first;
    if !ok {
        return None;
    }
    let [_, q, key, v] = &f.of.reads[..] else {
        unreachable!("set above")
    };
    for (was, now) in [(grad, &dv.b), (v, &dw.b), (key, &dq.b), (q, &dk.b)] {
        if was == now || f.gone.contains(&now.buf) {
            continue;
        }
        // Made again from the same elements, for this kernel alone.
        let maker = uses.maker(now.buf).filter(|_| dead(now.buf))?;
        let first = uses.maker(was.buf)?;
        let mut same = (*p.kernels[maker]).clone();
        same.rename(now.buf, was.buf);
        let unchanged = |b: &BufferId| uses.writers[b.index()].iter().all(|&w| w < first);
        let place = |m: &Matrix| (m.offset, m.ld, m.batch_stride);
        let ok = same.body == p.kernels[first].body
            && place(was) == place(now)
            && p.kernels[maker].writes() == [now.buf]
            && uses.readers[now.buf.index()].iter().all(|&r| f.owns(r))
            && p.kernels[first].reads().iter().all(unchanged);
        if !ok {
            return None;
        }
        f.gone.push(now.buf);
        f.copies.push(maker);
    }
    f.gone.extend([to_weights, to_scores]);
    f.g = Some(grad.clone());
    f.grads = [dq, dk, dv].map(|g| (g.c.clone(), adds(g))).to_vec();
    Some(f)
}

/// Kernel `i` as a GEMM of f32 that transposes its operands as `turned` says
/// and does nothing else.
fn plain(p: &KernelProgram, i: usize, turned: [bool; 2]) -> Option<&Gemm> {
    times(p, i, turned, 1.0)
}

/// The same with a product times `alpha`.
fn times(p: &KernelProgram, i: usize, turned: [bool; 2], alpha: f32) -> Option<&Gemm> {
    let KernelBody::Gemm(g) = &p.kernels[i].body else {
        return None;
    };
    let ok = [g.ta, g.tb] == turned
        && g.alpha == alpha
        && [0.0, 1.0].contains(&g.beta)
        && (g.pick.is_none() && g.factors.is_none() && g.limits().next().is_none())
        && [&g.a, &g.b, &g.c].iter().all(|m| m.dtype == DType::F32);
    ok.then_some(g)
}

/// Whether `g` adds to what C holds.
fn adds(g: &Gemm) -> bool {
    g.beta != 0.0
}

/// How many matrices of the mask that `a` loads each loop of the batches
/// moves on, with the extent of the loop. `None` if the mask is no matrix of
/// a bool for each query and key.
fn batches(l: &LoopNest, a: &Access, m: usize, keys: usize) -> Option<Vec<(usize, usize)>> {
    let [outer @ .., q, key] = &a.strides[..] else {
        return None;
    };
    let each = (m * keys) as isize;
    let mut of = l.outer.iter().zip(outer);
    let whole = of.all(|(_, &s)| s >= 0 && s % each == 0);
    ((*q, *key, a.offset) == (keys as isize, 1, 0) && a.index.is_none() && whole).then(|| {
        l.outer
            .iter()
            .zip(outer)
            .map(|(&n, &s)| (n, (s / each) as usize))
            .collect()
    })
}

/// What a kernel that computes the softmax of masked scores reads.
struct Softmax {
    scores: BufferId,
    scale: Option<f64>,
    mask: Access,
}

/// The instruction that sets `r`.
fn set(pass: &Pass, r: Reg) -> Option<&Inst> {
    pass.insts.iter().find(|i| i.0 == r).map(|i| &i.1)
}

/// The buffer that `r` loads, whose rows over the loops `ext` lie one after
/// another.
fn loads(pass: &Pass, r: Reg, ext: &[usize]) -> Option<BufferId> {
    match set(pass, r)? {
        Inst::Load(a) if whole(a, ext) => Some(a.buf),
        _ => None,
    }
}

fn whole(a: &Access, ext: &[usize]) -> bool {
    let mut below = 1;
    a.offset == 0
        && a.index.is_none()
        && ext.iter().zip(&a.strides).rev().all(|(&e, &s)| {
            let ok = e == 1 || s == below;
            below *= e as isize;
            ok
        })
}

/// `r` without the constant that it is multiplied by last.
fn unscaled(pass: &Pass, r: Reg) -> (Reg, Option<f64>) {
    if let Some(Inst::Binary(BinaryOp::Mul, x, c)) = set(pass, r)
        && let Some(Inst::Const(c)) = set(pass, *c)
    {
        return (*x, Some(*c));
    }
    (r, None)
}

impl Softmax {
    /// `l` as one that stores its weights in `weights`.
    fn of(p: &KernelProgram, l: &LoopNest, weights: BufferId) -> Option<Softmax> {
        let [top, exp, div] = &l.passes[..] else {
            return None;
        };
        let ([max], [sum], [], [], [e], [w]) = (
            &top.reductions[..],
            &exp.reductions[..],
            &div.reductions[..],
            &top.stores[..],
            &exp.stores[..],
            &div.stores[..],
        ) else {
            return None;
        };
        let ext = [&l.outer[..], &top.inner[..]].concat();
        let Some(Inst::Unary(UnaryOp::Exp, x)) = set(exp, sum.value) else {
            return None;
        };
        let Some(Inst::Binary(BinaryOp::Sub, x, by)) = set(exp, *x) else {
            return None;
        };
        let Some(Inst::Binary(BinaryOp::Div, y, total)) = set(div, w.value) else {
            return None;
        };
        let one = |pass: &Pass| pass.inner == top.inner && pass.limit.is_none();
        let stores =
            |s: &crate::Store| s.access.buf == weights && whole(&s.access, &ext) && !s.accumulate;
        let ok = [top, exp, div].into_iter().all(one)
            && top.inner.len() == 1
            && (max.op, sum.op) == (ReduceOp::Max, ReduceOp::Sum)
            && (*by, *total, e.value) == (max.acc, sum.acc, sum.value)
            && loads(div, *y, &ext) == Some(weights)
            && [e, w].into_iter().all(stores);
        let first = Softmax::masked(p, top, max.value, &ext).filter(|_| ok)?;
        let again = Softmax::masked(p, exp, *x, &ext)?;
        ((first.scores, first.scale, &first.mask) == (again.scores, again.scale, &again.mask))
            .then_some(first)
    }

    /// `r` as `where(mask, scores * scale, -inf)`.
    fn masked(p: &KernelProgram, pass: &Pass, r: Reg, ext: &[usize]) -> Option<Softmax> {
        let Some(Inst::Select(keep, x, low)) = set(pass, r) else {
            return None;
        };
        // A program writes -1e39 for the -inf of an f32.
        let hides =
            matches!(set(pass, *low), Some(Inst::Const(c)) if *c as f32 == f32::NEG_INFINITY);
        let Some(Inst::Load(mask)) = set(pass, *keep).filter(|_| hides) else {
            return None;
        };
        let (x, scale) = unscaled(pass, *x);
        (p.buffer(mask.buf).dtype == DType::Bool).then_some(Softmax {
            scores: loads(pass, x, ext)?,
            scale,
            mask: mask.clone(),
        })
    }

    /// The gradient of the weights that `l` reads, that of the scores that it
    /// makes of them and the scale that it multiplies by.
    fn gradient(
        &self,
        p: &KernelProgram,
        l: &LoopNest,
        weights: BufferId,
    ) -> Option<(BufferId, BufferId, f32)> {
        let [dot, slope] = &l.passes[..] else {
            return None;
        };
        let ([sum], [], [], [s]) = (
            &dot.reductions[..],
            &dot.stores[..],
            &slope.reductions[..],
            &slope.stores[..],
        ) else {
            return None;
        };
        let ext = [&l.outer[..], &dot.inner[..]].concat();
        let Some(Inst::Binary(BinaryOp::Mul, w, d)) = set(dot, sum.value) else {
            return None;
        };
        let (kept, scale) = unscaled(slope, s.value);
        let Some(Inst::Select(keep, x, none)) = set(slope, kept) else {
            return None;
        };
        let Some(Inst::Binary(BinaryOp::Mul, w2, diff)) = set(slope, *x) else {
            return None;
        };
        let Some(Inst::Binary(BinaryOp::Sub, d2, by)) = set(slope, *diff) else {
            return None;
        };
        let to_weights = loads(dot, *d, &ext)?;
        let ok = dot.inner == slope.inner
            && [dot, slope].iter().all(|pass| pass.limit.is_none())
            && (sum.op, *by) == (ReduceOp::Sum, sum.acc)
            && matches!(set(slope, *keep), Some(Inst::Load(a)) if *a == self.mask)
            && matches!(set(slope, *none), Some(Inst::Const(0.0)))
            && loads(dot, *w, &ext) == Some(weights)
            && loads(slope, *w2, &ext) == Some(weights)
            && loads(slope, *d2, &ext) == Some(to_weights)
            && p.buffer(s.access.buf).dtype == DType::F32
            && whole(&s.access, &ext)
            && !s.accumulate;
        let scale = scale.unwrap_or(1.0) as f32;
        ok.then_some((to_weights, s.access.buf, scale))
    }
}
