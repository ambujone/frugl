//! The text of loop kernels.
//!
//! A kernel's text refers to memory only through pointers whose byte
//! offsets in the arena it receives as arguments, so kernels that differ
//! only in where their buffers live have the same text. The text is the
//! common subset of C99 and CUDA C++, with the macros of `frugl_cuda.h`
//! for what only CUDA has.

use crate::passes::passes;
use crate::{BLOCK, Launch, MAX_GRID, PARTS, SCAN_BLOCK, inner};
use frugl_codegen_c::CgError;
use frugl_codegen_c::expr::{element, inst, reg_ty, storage_ty, store};
use frugl_ir::{DType, ReduceOp};
use frugl_sched::{
    Access, BufKind, BufferId, Inst, KernelProgram, LoopNest, Pass, Reduction, Reg, Store,
};
use std::fmt::Write;

/// Partial results that one thread adds up in each of the two steps that
/// combine the reductions of a block.
const FOLD: usize = 16;

/// The rows of a scatter_add that a thread looks at and loads at once.
const AHEAD: usize = 16;

/// The first line of a kernel that writes params or state after a kernel
/// that checked a runtime index: it does nothing if the step has failed.
pub const GUARD: &str = "    if (*(const int *)A_ != FRUGL_OK)\n        return;\n";

/// A kernel function and how one kernel launches it.
pub struct Kernel {
    /// The function after its name: arguments and body.
    pub text: String,
    /// The byte offset in the arena of each pointer argument.
    pub offsets: Vec<i64>,
    pub grid: usize,
    pub block: usize,
    /// Parts of the function between waits, which the emulation runs one
    /// after another for all threads of a block.
    pub phases: usize,
}

/// The function that runs `l` as `launch`. With `guard` it first reads the
/// step status and does nothing after a failure. Nothing reads the buffers
/// `unread` past the limit of the passes that store them.
pub fn kernel(
    p: &KernelProgram,
    addr: &[u64],
    l: &LoopNest,
    launch: Launch,
    guard: bool,
    unread: &[BufferId],
) -> Result<Kernel, CgError> {
    let ptrs = Ptrs::new(p, l, matches!(launch, Launch::Rows { .. }));
    let rows: usize = l.outer.iter().product();
    let mut w = String::new();
    let args: String = (0..ptrs.list.len())
        .map(|k| format!(", long o{k}"))
        .collect();
    writeln!(w, "(uint8_t *A_{args})\n{{").unwrap();
    if guard {
        w.push_str(GUARD);
    }
    let (threads, block, phases) = match launch {
        Launch::Elementwise => {
            let ext = [&l.outer[..], &l.passes[0].inner[..]].concat();
            let n = ext.iter().try_fold(1usize, |n, &e| n.checked_mul(e));
            let n = n.ok_or_else(|| too_large(l))?;
            elementwise(&mut w, p, &ptrs, l, &ext, n);
            (n, BLOCK, 1)
        }
        Launch::Rows { threads, lanes } => {
            if (0..l.passes.len()).any(|i| inner(l, i) > u32::MAX as usize) {
                return Err(too_large(l));
            }
            let phases = by_rows(&mut w, p, &ptrs, l, (threads, lanes), unread);
            (
                rows.checked_mul(threads).ok_or_else(|| too_large(l))?,
                threads * lanes,
                phases,
            )
        }
        Launch::Threads => {
            in_order(&mut w, p, &ptrs, l, l.outer.len(), BLOCK);
            (rows, BLOCK, 1)
        }
        Launch::Scatter => {
            scatter(&mut w, p, &ptrs, l, rows);
            (rows * PARTS, BLOCK, 1)
        }
        Launch::Scan => {
            let lead = l.outer.len() - l.ordered;
            in_order(&mut w, p, &ptrs, l, lead, SCAN_BLOCK);
            (l.outer[..lead].iter().product(), SCAN_BLOCK, 1)
        }
        Launch::Serial => {
            in_order(&mut w, p, &ptrs, l, 0, 1);
            (1, 1, 1)
        }
    };
    writeln!(w, "}}").unwrap();
    let grid = threads.div_ceil(block).max(1);
    if grid > MAX_GRID {
        return Err(too_large(l));
    }
    Ok(Kernel {
        text: w,
        offsets: ptrs.offsets(p, addr),
        grid,
        block,
        phases,
    })
}

fn too_large(l: &LoopNest) -> CgError {
    CgError(format!(
        "a kernel over {:?} has too many iterations for one CUDA launch",
        l.outer
    ))
}

/// True if `pass` loads or stores at a runtime index, which it checks and
/// reports in the step status.
pub fn indexed(pass: &Pass) -> bool {
    pass.stores.iter().any(|s| s.access.index.is_some())
        || pass
            .insts
            .iter()
            .any(|(_, i)| matches!(i, Inst::Load(a) if a.index.is_some()))
}

/// True if `l` may set the step status: it checks runtime indices or
/// whether f16 holds what it stores. Copies of params set the status of the
/// next step instead.
pub fn reports(p: &KernelProgram, l: &LoopNest) -> bool {
    l.passes.iter().any(indexed) || checks(p, l, false)
}

/// True if `l` checks what it stores in copies of params or, without
/// `copies`, in any other buffer.
fn checks(p: &KernelProgram, l: &LoopNest, copies: bool) -> bool {
    let mut stores = l.passes.iter().flat_map(|pass| &pass.stores);
    stores.any(|s| s.checked && is_copy(p, s.access.buf) == copies)
}

fn is_copy(p: &KernelProgram, b: BufferId) -> bool {
    p.buffer(b).kind == BufKind::Copy
}

/// The memory a kernel reads and writes: one pointer `b{k}` per pair of
/// buffer and element offset, in order of first use, to the element at that
/// offset. Accesses then index from 0.
struct Ptrs {
    list: Vec<(BufferId, isize, bool)>,
    /// The quantized buffers. Each has one pointer, to its start, since a
    /// quantized element is found from its index in the buffer.
    whole: Vec<BufferId>,
    /// The states of a scan that a thread keeps in arrays of its own, which
    /// have the numbers after those of the pointers, and their lengths.
    own: Vec<(BufferId, usize)>,
    /// The outer loops, which an index in such an array leaves out.
    outer: usize,
}

/// The limit that a row kernel stops `pass` at, if it has one inner loop.
fn limit(pass: &Pass) -> Option<Access> {
    let l = pass.limit.filter(|_| pass.inner.len() == 1)?;
    Some(Access {
        buf: l.buf,
        offset: l.offset as isize,
        strides: Vec::new(),
        index: None,
    })
}

impl Ptrs {
    /// The pointers of `l`, with those to its limits if `limits`.
    fn new(p: &KernelProgram, l: &LoopNest, limits: bool) -> Ptrs {
        let whole = (0..p.buffers.len())
            .map(|b| BufferId(b as u32))
            .filter(|&b| p.buffer(b).dtype.is_quantized())
            .collect();
        let mut ptrs = Ptrs {
            list: Vec::new(),
            whole,
            own: p.private(l),
            outer: l.outer.len(),
        };
        for pass in &l.passes {
            if let Some(a) = limit(pass).filter(|_| limits) {
                ptrs.add(&a, false);
            }
            for (_, i) in &pass.insts {
                if let Inst::Load(a) = i {
                    ptrs.add(a, false);
                }
            }
            for st in &pass.stores {
                ptrs.add(&st.access, true);
            }
        }
        ptrs
    }

    /// The offset in `a`'s buffer of the pointer that `a` reads through.
    fn base(&self, a: &Access) -> isize {
        match self.whole.contains(&a.buf) {
            true => 0,
            false => a.offset,
        }
    }

    fn add(&mut self, a: &Access, written: bool) {
        if self.own.iter().any(|o| o.0 == a.buf) {
            return;
        }
        let at = self.base(a);
        match self.list.iter_mut().find(|e| (e.0, e.1) == (a.buf, at)) {
            Some(e) => e.2 |= written,
            None => self.list.push((a.buf, at, written)),
        }
    }

    /// `a` relative to its pointer.
    fn local(&self, a: &Access) -> Access {
        if let Some(i) = self.own.iter().position(|o| o.0 == a.buf) {
            let mut strides = a.strides.clone();
            strides[..self.outer].fill(0);
            return Access {
                buf: BufferId((self.list.len() + i) as u32),
                offset: 0,
                strides,
                index: None,
            };
        }
        let at = self.base(a);
        let k = self
            .list
            .iter()
            .position(|e| (e.0, e.1) == (a.buf, at))
            .unwrap();
        Access {
            buf: BufferId(k as u32),
            offset: a.offset - at,
            ..a.clone()
        }
    }

    /// Declares the pointers and the step status for a kernel that
    /// [`reports`].
    fn declare(&self, w: &mut String, p: &KernelProgram, l: &LoopNest) {
        for (k, &(b, _, written)) in self.list.iter().enumerate() {
            let ty = storage_ty(p.buffer(b).dtype);
            let q = if written { "" } else { "const " };
            writeln!(w, "    {q}{ty} *b{k} = ({q}{ty} *)(A_ + o{k});").unwrap();
        }
        for (i, &(b, n)) in self.own.iter().enumerate() {
            let ty = storage_ty(p.buffer(b).dtype);
            // The first step of a scan loads its state too, though it drops the
            // value, so the array has to be set before.
            writeln!(w, "    {ty} b{}[{n}] = {{0}};", self.list.len() + i).unwrap();
        }
        if reports(p, l) {
            writeln!(w, "    int *status_ = (int *)A_;").unwrap();
        }
        if checks(p, l, true) {
            writeln!(w, "    int *next_ = (int *)A_ + 1;").unwrap();
        }
    }

    /// The byte offset of each pointer in the arena.
    fn offsets(&self, p: &KernelProgram, addr: &[u64]) -> Vec<i64> {
        self.list
            .iter()
            .map(|&(b, off, _)| match off {
                0 => addr[b.index()] as i64,
                _ => addr[b.index()] as i64 + off as i64 * p.buffer(b).dtype.size() as i64,
            })
            .collect()
    }
}

/// What a GEMV does with each element of C that it stores, as text and the
/// byte offsets in the arena of its pointer arguments `q0`, `q1` and so on.
pub struct Tail {
    pub text: String,
    pub offsets: Vec<i64>,
}

/// The first instruction of a tail, which stands for the element of C. No
/// program has a constant with these bits.
const STORED: u64 = 0x7ff8_6672_7567_6c21;

/// The loops `tail`, one after another, for the thread that stores element
/// `c` of a C: iteration `e_` of each, with the element in `v_`. The first
/// pass stores it, so a pass that reads it back has it in a register.
pub fn tail(p: &KernelProgram, addr: &[u64], c: Access, tail: &[&LoopNest]) -> Tail {
    let r = Reg(0);
    let mut l = LoopNest {
        outer: tail[0].outer.clone(),
        parallel: true,
        ordered: 0,
        regs: vec![DType::F32],
        passes: vec![Pass {
            insts: vec![(r, Inst::Const(f64::from_bits(STORED)))],
            stores: vec![Store {
                access: c,
                value: r,
                accumulate: false,
                checked: false,
            }],
            ..Pass::default()
        }],
    };
    for t in tail {
        let base = l.regs.len() as u32;
        l.passes.extend(t.passes.iter().map(|x| x.renumbered(base)));
        l.regs.extend(&t.regs);
    }
    let mut l = passes(p, addr, &l);
    l.passes[0].insts.remove(0);
    let ptrs = Ptrs::new(p, &l, false);
    let mut text = String::new();
    digits(&mut text, "", "e_", &l.outer, 0, "u");
    for (k, &(b, _, written)) in ptrs.list.iter().enumerate() {
        let ty = storage_ty(p.buffer(b).dtype);
        let q = if written { "" } else { "const " };
        writeln!(text, "{q}{ty} *b{k} = ({q}{ty} *)(A_ + q{k});").unwrap();
    }
    writeln!(text, "float r0 = v_;").unwrap();
    for pass in &l.passes {
        iteration(&mut text, "", p, &ptrs, &l, pass, &mut 0);
    }
    Tail {
        text,
        offsets: ptrs.offsets(p, addr),
    }
}

/// Defines `long i{first}`, `i{first + 1}`, ... as the digits of `v` in
/// the radix of `extents`. `sfx` is the suffix of constants of `v`'s type.
fn digits(w: &mut String, pad: &str, v: &str, extents: &[usize], first: usize, sfx: &str) {
    for k in 0..extents.len() {
        let below: usize = extents[k + 1..].iter().product();
        let mut d = v.to_string();
        if below > 1 {
            d = format!("{d} / {below}{sfx}");
        }
        if extents[k] == 1 {
            d = "0".into();
        } else if k > 0 {
            d = format!("{d} % {}{sfx}", extents[k]);
        }
        writeln!(w, "{pad}long i{} = (long)({d});", first + k).unwrap();
    }
}

/// Defines `t_`, the number of this thread among the `n` that have work,
/// and returns from the others, in blocks of `block`. Returns the suffix of
/// constants of its type.
fn thread(w: &mut String, n: usize, block: usize) -> &'static str {
    let (ty, sfx) = if n > u32::MAX as usize {
        ("unsigned long long", "ull")
    } else {
        ("unsigned", "u")
    };
    writeln!(
        w,
        "    {ty} t_ = ({ty})blockIdx.x * {block}u + threadIdx.x;"
    )
    .unwrap();
    writeln!(w, "    if (t_ >= {n}{sfx})\n        return;").unwrap();
    sfx
}

/// The element `a` reaches. A runtime index is first checked into a local
/// `x{n}`, numbered from `*ix`, on a line of its own in `pre`.
fn checked(pre: &mut String, pad: &str, ptrs: &Ptrs, a: &Access, ix: &mut usize) -> String {
    let a = ptrs.local(a);
    let Some(idx) = &a.index else {
        return element(&a, None);
    };
    let x = format!("x{ix}");
    *ix += 1;
    writeln!(
        pre,
        "{pad}long {x} = frugl_index(status_, r{}, {});",
        idx.reg.0, idx.bound
    )
    .unwrap();
    element(&a, Some(&x))
}

/// One iteration of `pass`: its instructions, its reductions into this
/// thread's accumulators and its stores.
fn iteration(
    w: &mut String,
    pad: &str,
    p: &KernelProgram,
    ptrs: &Ptrs,
    l: &LoopNest,
    pass: &Pass,
    ix: &mut usize,
) {
    for (r, i) in &pass.insts {
        let mut pre = String::new();
        let rhs = inst(p, &l.regs, *r, i, |a| checked(&mut pre, pad, ptrs, a, ix));
        w.push_str(&pre);
        writeln!(w, "{pad}{} r{} = {rhs};", reg_ty(l.regs[r.index()]), r.0).unwrap();
    }
    for red in &pass.reductions {
        let (a, v) = (red.acc.0, red.value.0);
        match red.op {
            ReduceOp::Sum if red.wide => writeln!(w, "{pad}w{a} = w{a} + (double)r{v};"),
            ReduceOp::Sum => writeln!(w, "{pad}r{a} = r{a} + r{v};"),
            ReduceOp::Max => writeln!(w, "{pad}r{a} = frugl_maxf(r{a}, r{v});"),
        }
        .unwrap();
    }
    for st in &pass.stores {
        let at = checked(w, pad, ptrs, &st.access, ix);
        let v = match st.checked {
            true => {
                let status = if is_copy(p, st.access.buf) {
                    "next_"
                } else {
                    "status_"
                };
                format!("frugl_cuda_fit_f16({status}, r{})", st.value.0)
            }
            false => store(p.buffer(st.access.buf).dtype, st.value),
        };
        if st.accumulate {
            writeln!(w, "{pad}{at} = {at} + {v};").unwrap();
        } else {
            writeln!(w, "{pad}{at} = {v};").unwrap();
        }
    }
}

/// Declares the accumulator of `red`, at the identity of its op. A wide
/// sum adds up in the f64 `w{acc}`.
fn accumulator(w: &mut String, pad: &str, red: &Reduction) {
    let a = red.acc.0;
    match red.op {
        ReduceOp::Sum if red.wide => writeln!(w, "{pad}double w{a} = 0.0;"),
        ReduceOp::Sum => writeln!(w, "{pad}float r{a} = 0.0f;"),
        ReduceOp::Max => writeln!(w, "{pad}float r{a} = -INFINITY;"),
    }
    .unwrap();
}

/// One thread per iteration: thread `t_` runs the iteration whose loop
/// indices are the digits of `t_` in the radix of the loop extents `ext`,
/// `n` in all.
fn elementwise(
    w: &mut String,
    p: &KernelProgram,
    ptrs: &Ptrs,
    l: &LoopNest,
    ext: &[usize],
    n: usize,
) {
    let sfx = thread(w, n, BLOCK);
    digits(w, "    ", "t_", ext, 0, sfx);
    ptrs.declare(w, p, l);
    iteration(w, "    ", p, ptrs, l, &l.passes[0], &mut 0);
}

/// One block of `threads` threads per outer iteration. Each pass is a
/// loop strided by `threads`. The threads of a block wait for each other
/// after each pass but the last, so later passes see its stores.
///
/// A reduction is combined in three steps with a wait after each: every
/// thread stores its partial result in shared memory, the first threads
/// each combine [`FOLD`] of those in order, and thread 0 combines theirs in
/// order and stores the result for all threads. So every thread gets the
/// same bits, on every run. A wide sum does all of this in f64 and is
/// rounded to f32 once.
///
/// A pass stops at its limit. The loop then goes on over the elements past
/// it to store the zeros, unless a later pass does or the buffer is one of
/// `unread`. No thread gets other elements for it, so the results have the
/// same bits as without.
///
/// Registers do not outlive a phase (see `frugl_cuda.h`), so every pass
/// first loads the accumulators of the passes before it from shared
/// memory. Returns the number of phases.
///
/// With more than one lane the block runs as many outer iterations at once.
/// Thread `lane_ + j_ * lanes` is thread `j_` of iteration `lane_` of them,
/// and each has its own part of the shared memory.
fn by_rows(
    w: &mut String,
    p: &KernelProgram,
    ptrs: &Ptrs,
    l: &LoopNest,
    (threads, lanes): (usize, usize),
    unread: &[BufferId],
) -> usize {
    // The place in shared memory of element `x` of this outer iteration.
    let own = |x: String| match lanes {
        1 => x,
        _ => format!("({x}) * {lanes}u + lane_"),
    };
    let count = |wide: bool| {
        let per_pass = |pass: &Pass| pass.reductions.iter().filter(|r| r.wide == wide).count();
        l.passes.iter().map(per_pass).max().unwrap_or(0)
    };
    let accs: usize = l.passes.iter().map(|pass| pass.reductions.len()).sum();
    if accs > 0 {
        writeln!(w, "    FRUGL_SHARED float acc_[{}];", accs * lanes).unwrap();
    }
    for (name, ty, n) in [
        ("pf_", "float", count(false)),
        ("pd_", "double", count(true)),
    ] {
        if n > 0 {
            writeln!(w, "    FRUGL_SHARED {ty} {name}[{}];", n * threads * lanes).unwrap();
        }
    }
    if lanes == 1 {
        writeln!(w, "    unsigned row_ = blockIdx.x, j_ = threadIdx.x;").unwrap();
    } else {
        writeln!(
            w,
            "    unsigned lane_ = threadIdx.x % {lanes}u, j_ = threadIdx.x / {lanes}u;"
        )
        .unwrap();
        writeln!(w, "    unsigned row_ = blockIdx.x * {lanes}u + lane_;").unwrap();
    }
    digits(w, "    ", "row_", &l.outer, 0, "u");
    ptrs.declare(w, p, l);

    let groups = threads / FOLD;
    let mut phase = 0;
    let mut wait = |w: &mut String| {
        phase += 1;
        writeln!(w, "    FRUGL_SYNC;\n    FRUGL_PHASE({phase}) {{").unwrap();
    };
    let mut ix = 0;
    // Accumulators of earlier passes and the next free slot of `acc_`.
    let mut done: Vec<u32> = Vec::new();
    writeln!(w, "    FRUGL_PHASE(0) {{").unwrap();
    for (i, pass) in l.passes.iter().enumerate() {
        let pad = "        ";
        writeln!(w, "{pad}/* pass {i} */").unwrap();
        for (slot, a) in done.iter().enumerate() {
            writeln!(w, "{pad}float r{a} = acc_[{}];", own(slot.to_string())).unwrap();
        }
        for red in &pass.reductions {
            accumulator(w, pad, red);
        }
        let n = inner(l, i);
        let end = match limit(pass) {
            Some(a) => {
                let at = element(&ptrs.local(&a), None);
                writeln!(w, "{pad}unsigned e_ = (unsigned)frugl_limit({at}, {n});").unwrap();
                "e_".into()
            }
            None => format!("{n}u"),
        };
        writeln!(w, "{pad}unsigned n_ = j_;").unwrap();
        writeln!(w, "{pad}for (; n_ < {end}; n_ += {threads}u) {{").unwrap();
        digits(w, "            ", "n_", &pass.inner, l.outer.len(), "u");
        iteration(w, "            ", p, ptrs, l, pass, &mut ix);
        writeln!(w, "{pad}}}").unwrap();
        // Later passes that all stop at the same limit read nothing past it.
        let rest = &l.passes[i + 1..];
        let stop = (rest.iter()).all(|q| (q.limit, &q.inner) == (pass.limit, &pass.inner));
        let later =
            |a: &Access| stop && rest.iter().flat_map(|q| &q.stores).any(|s| s.access == *a);
        let zeros: Vec<_> = (pass.stores.iter())
            .filter(|s| limit(pass).is_some() && !later(&s.access))
            .filter(|s| !unread.contains(&s.access.buf))
            .collect();
        if !zeros.is_empty() {
            writeln!(w, "{pad}for (; n_ < {n}u; n_ += {threads}u) {{").unwrap();
            digits(w, "            ", "n_", &pass.inner, l.outer.len(), "u");
            for s in zeros {
                let at = element(&ptrs.local(&s.access), None);
                writeln!(w, "            {at} = 0;").unwrap();
            }
            writeln!(w, "{pad}}}").unwrap();
        }

        // Where each reduction keeps the partial results of the threads.
        let (mut nf, mut nd) = (0, 0);
        let partial: Vec<(&str, usize)> = pass
            .reductions
            .iter()
            .map(|red| {
                let (name, k) = if red.wide {
                    ("pd_", &mut nd)
                } else {
                    ("pf_", &mut nf)
                };
                *k += 1;
                (name, (*k - 1) * threads)
            })
            .collect();
        let part =
            |at: &(&str, usize), x: &str| format!("{}[{}]", at.0, own(format!("{}{x}", at.1)));
        let join = |red: &Reduction, x: &str, y: &str| match red.op {
            ReduceOp::Sum => format!("{x} = {x} + {y};"),
            ReduceOp::Max => format!("{x} = frugl_maxf({x}, {y});"),
        };
        for (red, at) in pass.reductions.iter().zip(&partial) {
            let v = if red.wide { 'w' } else { 'r' };
            writeln!(w, "{pad}{} = {v}{};", part(at, " + j_"), red.acc.0).unwrap();
        }
        writeln!(w, "    }}").unwrap();
        if !pass.reductions.is_empty() {
            let ty = |red: &Reduction| if red.wide { "double" } else { "float" };
            wait(w);
            writeln!(w, "{pad}if (j_ < {groups}u) {{").unwrap();
            for (k, (red, at)) in pass.reductions.iter().zip(&partial).enumerate() {
                let first = part(at, &format!(" + j_ * {FOLD}u"));
                writeln!(w, "{pad}    {} v{k}_ = {first};", ty(red)).unwrap();
            }
            writeln!(w, "{pad}    for (unsigned q_ = 1; q_ < {FOLD}u; q_++) {{").unwrap();
            for (k, (red, at)) in pass.reductions.iter().zip(&partial).enumerate() {
                let y = part(at, &format!(" + j_ * {FOLD}u + q_"));
                writeln!(w, "{pad}        {}", join(red, &format!("v{k}_"), &y)).unwrap();
            }
            writeln!(w, "{pad}    }}").unwrap();
            for (k, at) in partial.iter().enumerate() {
                let first = part(at, &format!(" + j_ * {FOLD}u"));
                writeln!(w, "{pad}    {first} = v{k}_;").unwrap();
            }
            writeln!(w, "{pad}}}\n    }}").unwrap();
            wait(w);
            writeln!(w, "{pad}if (j_ == 0) {{").unwrap();
            for (k, (red, at)) in pass.reductions.iter().zip(&partial).enumerate() {
                writeln!(w, "{pad}    {} v{k}_ = {};", ty(red), part(at, "")).unwrap();
            }
            writeln!(w, "{pad}    for (unsigned q_ = 1; q_ < {groups}u; q_++) {{").unwrap();
            for (k, (red, at)) in pass.reductions.iter().zip(&partial).enumerate() {
                let y = part(at, &format!(" + q_ * {FOLD}u"));
                writeln!(w, "{pad}        {}", join(red, &format!("v{k}_"), &y)).unwrap();
            }
            writeln!(w, "{pad}    }}").unwrap();
            for (k, red) in pass.reductions.iter().enumerate() {
                let cast = if red.wide { "(float)" } else { "" };
                let slot = own(done.len().to_string());
                writeln!(w, "{pad}    acc_[{slot}] = {cast}v{k}_;").unwrap();
                done.push(red.acc.0);
            }
            writeln!(w, "{pad}}}\n    }}").unwrap();
        }
        if i + 1 < l.passes.len() {
            wait(w);
        }
    }
    phase + 1
}

/// [`PARTS`] threads per outer iteration of a scatter_add. Thread `p_` of
/// them adds up the rows of the result whose index is `p_` modulo `PARTS`,
/// each in the order of the tokens as C does. It finds its tokens in the
/// next [`AHEAD`] ones, loads their values at once and keeps the sum of the
/// last row in a register.
fn scatter(w: &mut String, p: &KernelProgram, ptrs: &Ptrs, l: &LoopNest, rows: usize) {
    let (last, first) = l.passes.split_last().unwrap();
    let outer = l.outer.len();
    let sfx = thread(w, rows * PARTS, BLOCK);
    writeln!(w, "    unsigned p_ = (unsigned)(t_ / {rows}{sfx});").unwrap();
    digits(w, "    ", &format!("(t_ % {rows}{sfx})"), &l.outer, 0, sfx);
    ptrs.declare(w, p, l);
    for pass in first {
        writeln!(
            w,
            "    for (unsigned n_ = p_; n_ < {}u; n_ += {PARTS}u) {{",
            pass.inner[0]
        )
        .unwrap();
        digits(w, "        ", "n_", &pass.inner, outer, "u");
        iteration(w, "        ", p, ptrs, l, pass, &mut 0);
        writeln!(w, "    }}").unwrap();
    }
    let n: usize = last.inner.iter().product();
    let sum = &last.stores[0];
    let ix = sum.access.index.as_ref().unwrap();
    let at = element(&ptrs.local(&sum.access), Some("to_"));
    let each =
        format!("        FRUGL_UNROLL_ALL\n        for (unsigned q_ = 0; q_ < {AHEAD}u; q_++)");
    let pad = " ".repeat(16);
    // The instructions that give the index, or the others, for token
    // `n_ + q_`.
    let insts = |w: &mut String, index: bool| {
        digits(w, &pad, "(n_ + q_)", &last.inner, outer, "u");
        for (r, i) in last.insts.iter().filter(|x| (x.0 == ix.reg) == index) {
            let rhs = inst(p, &l.regs, *r, i, |a| element(&ptrs.local(a), None));
            writeln!(w, "{pad}{} r{} = {rhs};", reg_ty(l.regs[r.index()]), r.0).unwrap();
        }
    };
    let (i, v, bound) = (ix.reg.0, sum.value.0, ix.bound);
    writeln!(w, "    long to_ = -1;\n    float s_ = 0.0f;").unwrap();
    writeln!(w, "    for (unsigned n_ = 0; n_ < {n}u; n_ += {AHEAD}u) {{").unwrap();
    writeln!(
        w,
        "        long x_[{AHEAD}];\n        float v_[{AHEAD}];\n        int any_ = 0;"
    )
    .unwrap();
    writeln!(
        w,
        "{each} {{\n            x_[q_] = -1;\n            if (n_ + q_ < {n}u) {{"
    )
    .unwrap();
    insts(w, true);
    writeln!(w, "{pad}long x = frugl_index(status_, r{i}, {bound});").unwrap();
    writeln!(w, "{pad}if ((unsigned)x % {PARTS}u == p_) {{").unwrap();
    writeln!(
        w,
        "{pad}    x_[q_] = x;\n{pad}    any_ = 1;\n{pad}}}\n            }}\n        }}"
    )
    .unwrap();
    writeln!(w, "        if (!any_)\n            continue;").unwrap();
    writeln!(
        w,
        "{each} {{\n            v_[q_] = 0.0f;\n            if (x_[q_] >= 0) {{"
    )
    .unwrap();
    insts(w, false);
    writeln!(w, "{pad}v_[q_] = r{v};\n            }}\n        }}").unwrap();
    writeln!(w, "{each} {{\n            if (x_[q_] >= 0) {{").unwrap();
    writeln!(
        w,
        "{pad}if (x_[q_] != to_) {{\n{pad}    if (to_ >= 0)\n{pad}        {at} = s_;"
    )
    .unwrap();
    writeln!(w, "{pad}    to_ = x_[q_];\n{pad}    s_ = {at};\n{pad}}}").unwrap();
    writeln!(
        w,
        "{pad}s_ = s_ + v_[q_];\n            }}\n        }}\n    }}"
    )
    .unwrap();
    writeln!(w, "    if (to_ >= 0)\n        {at} = s_;").unwrap();
}

/// One thread per iteration of the first `split` outer loops, in blocks of
/// `block`, or the first thread of the block for all of it if there are none.
/// A thread runs the other outer loops, the passes and their inner loops in
/// order, as C does, so it may accumulate into memory and store through a
/// runtime index.
fn in_order(
    w: &mut String,
    p: &KernelProgram,
    ptrs: &Ptrs,
    l: &LoopNest,
    split: usize,
    block: usize,
) {
    let mut depth = 1;
    let ind = |d: usize| "    ".repeat(d);
    if block > 1 {
        let threads = &l.outer[..split];
        let sfx = thread(w, threads.iter().product(), block);
        digits(w, "    ", "t_", threads, 0, sfx);
    }
    ptrs.declare(w, p, l);
    for (k, &n) in l.outer.iter().enumerate().skip(split) {
        writeln!(
            w,
            "{}for (long i{k} = 0; i{k} < {n}; i{k}++) {{",
            ind(depth)
        )
        .unwrap();
        depth += 1;
    }
    let mut ix = 0;
    for pass in &l.passes {
        let base = depth;
        for red in &pass.reductions {
            accumulator(w, &ind(base), red);
        }
        let mut d = base;
        writeln!(w, "{}{{", ind(d)).unwrap();
        d += 1;
        for (j, &n) in pass.inner.iter().enumerate() {
            let k = l.outer.len() + j;
            writeln!(w, "{}for (long i{k} = 0; i{k} < {n}; i{k}++) {{", ind(d)).unwrap();
            d += 1;
        }
        iteration(w, &ind(d), p, ptrs, l, pass, &mut ix);
        while d > base {
            d -= 1;
            writeln!(w, "{}}}", ind(d)).unwrap();
        }
        for red in pass.reductions.iter().filter(|r| r.wide) {
            let a = red.acc.0;
            writeln!(w, "{}float r{a} = (float)w{a};", ind(base)).unwrap();
        }
    }
    while depth > 1 {
        depth -= 1;
        writeln!(w, "{}}}", ind(depth)).unwrap();
    }
}
