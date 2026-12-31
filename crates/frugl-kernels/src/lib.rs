//! frugl's own kernels: runs a [`KernelProgram`] on the CPU without a C
//! compiler. The loops of each instruction and the matrix product are
//! compiled with frugl, and [`Step`] joins them when a program is loaded.
//! No machine code is written at run time.
//!
//! A step gives the bits of the interpreter and of the generated C with the
//! portable GEMM, on any number of threads. With a [`Blas`] the matrix
//! products are those of a library, which promises no bits.

mod blas;
mod conv;
mod gemm;
mod loops;
mod pool;
mod value;

pub use blas::{Blas, Sgemm};
use frugl_ir::DType;
use frugl_sched::{Conv, ConvOf, Gemm, Kernel, KernelBody, KernelProgram, Limit};
use gemm::{Each, Product, alone};
use loops::Loops;
use pool::Pool;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use value::Mem;

/// Threads split a loop kernel from this many iterations on.
const MIN_WORK: usize = 1 << 15;

/// Threads split a matrix product or a convolution from this many
/// multiply-adds on.
const MIN_FLOPS: usize = 1 << 20;

/// An i32 of the step was used as an index and is out of range, or [`Keep`]
/// could not bring a matrix.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct IndexError;

/// What brings the matrices of tables that lie on the disk into the memory,
/// `frugl_keep` of `frugl_rt.h`. A program that
/// [keeps experts](KernelProgram::keeps_experts) finds it in the arena before
/// the tables.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Keep {
    pub on: *mut c_void,
    pub need: unsafe extern "C" fn(
        on: *mut c_void,
        table: c_int,
        first: c_int,
        n: c_int,
        ids: *const c_int,
        slot: *mut c_int,
        turn: *mut c_int,
    ),
    pub wait: unsafe extern "C" fn(on: *mut c_void, table: c_int, slot: c_int) -> c_int,
}

/// A program ready to run in an arena.
pub struct Step {
    kernels: Vec<Ready>,
    /// The arena offset and the bytes of each input, and the offset of each
    /// scalar.
    inputs: Vec<(u64, usize)>,
    scalars: Vec<u64>,
    /// The offsets of the persistent tensors, the outputs and the loss.
    persistent: Vec<u64>,
    outputs: Vec<u64>,
    loss: Option<u64>,
    blas: Option<Blas>,
    threads: usize,
    /// Threads split a matrix product or a convolution from this many
    /// multiply-adds on.
    min_flops: usize,
    pool: Mutex<Pool>,
}

/// A kernel with the arena offsets of what it uses.
enum Ready {
    Loops(Vec<Loops>),
    Gemm(Box<Gemm>, Places),
    /// The arena offsets of the args, of the room for packed filters and of
    /// the result.
    Conv(Box<Conv>, [u64; 3], u64),
}

/// The arena offsets of the matrices of a GEMM, of the scales of B and of
/// the numbers that it reads when it runs.
struct Places {
    a: u64,
    b: u64,
    scales: u64,
    c: u64,
    n_limit: Option<u64>,
    k_limit: Option<u64>,
    pick: Option<u64>,
    /// Where [`Keep`] is, the table that B is of and its first matrix, if
    /// the matrices of B come from the disk.
    keep: Option<(u64, usize, usize)>,
}

/// The matrices of a table that a GEMM reads from the disk.
struct Kept {
    keep: Keep,
    table: c_int,
    /// The place in the memory of each matrix that it picks.
    slot: Vec<c_int>,
}

// SAFETY: several threads may wait at once.
unsafe impl Sync for Kept {}

impl Kept {
    /// The place of matrix `x` and whether the disk gave it.
    fn wait(&self, x: usize) -> (usize, bool) {
        let slot = self.slot[x];
        // SAFETY: `need` gave this place.
        let failed = unsafe { (self.keep.wait)(self.keep.on, self.table, slot) };
        (slot as usize, failed == 0)
    }
}

#[derive(Copy, Clone)]
struct Arena(*mut u8);

// SAFETY: the threads of a kernel write different elements, and none reads
// what another one writes.
unsafe impl Sync for Arena {}

impl Arena {
    /// The address of the byte `at`.
    ///
    /// # Safety
    ///
    /// `at` lies in the arena.
    unsafe fn at<T>(&self, at: u64) -> *mut T {
        // SAFETY: the caller gives an offset in the arena.
        unsafe { self.0.add(at as usize).cast() }
    }
}

impl Step {
    /// Prepares `p`, whose buffers are at the arena offsets `addr`, to run on
    /// `threads` threads, the caller included. The matrix products run in
    /// `blas` if there is one.
    pub fn new(p: &KernelProgram, addr: &[u64], threads: usize, blas: Option<Blas>) -> Step {
        Step::split_from([MIN_WORK, MIN_FLOPS], p, addr, threads, blas)
    }

    /// [`Step::new`] with small kernels split too, for tests of the threads
    /// on small programs.
    #[doc(hidden)]
    pub fn new_split(p: &KernelProgram, addr: &[u64], threads: usize, blas: Option<Blas>) -> Step {
        Step::split_from([0, 0], p, addr, threads, blas)
    }

    fn split_from(
        [min_work, min_flops]: [usize; 2],
        p: &KernelProgram,
        addr: &[u64],
        threads: usize,
        blas: Option<Blas>,
    ) -> Step {
        let at = |b: &frugl_sched::BufferId| addr[b.index()];
        let loss = p.outputs.iter().find(|(name, b)| {
            let b = p.buffer(*b);
            name == "loss" && b.dtype == DType::F32 && b.elems == 1
        });
        Step {
            kernels: (p.kernels.iter())
                .map(|k| Ready::new(p, addr, k, min_work))
                .collect(),
            inputs: (p.inputs.iter())
                .map(|b| (at(b), p.buffer(*b).bytes() as usize))
                .collect(),
            scalars: p.scalars.iter().map(at).collect(),
            persistent: p.persistent.iter().map(at).collect(),
            outputs: p.outputs.iter().map(|(_, b)| at(b)).collect(),
            loss: loss.map(|(_, b)| at(b)),
            blas,
            threads: threads.max(1),
            min_flops,
            pool: Mutex::new(Pool::new(threads)),
        }
    }

    /// The arena offset of each persistent tensor.
    pub fn persistent(&self) -> &[u64] {
        &self.persistent
    }

    /// The arena offset of each output.
    pub fn outputs(&self) -> &[u64] {
        &self.outputs
    }

    /// Runs the step and gives the output `loss`, or 0 without one. After an
    /// index error no later kernel has run.
    ///
    /// # Safety
    ///
    /// `arena` has room for every buffer of the program, starts at a multiple
    /// of 16 bytes and is used by nothing else during the call. Its
    /// persistent tensors are set. Each of `inputs` has the bytes of that
    /// input of the program, and `scalars` a value for each scalar.
    pub unsafe fn run(
        &self,
        arena: *mut u8,
        inputs: &[*const c_void],
        scalars: &[f32],
    ) -> Result<f32, IndexError> {
        assert_eq!(inputs.len(), self.inputs.len());
        assert_eq!(scalars.len(), self.scalars.len());
        let arena = Arena(arena);
        // SAFETY: the caller vouches for the arena and the inputs.
        unsafe {
            for (&(at, bytes), &from) in self.inputs.iter().zip(inputs) {
                std::ptr::copy_nonoverlapping(from.cast::<u8>(), arena.at(at), bytes);
            }
            for (&at, &v) in self.scalars.iter().zip(scalars) {
                *arena.at(at) = v;
            }
            for k in &self.kernels {
                self.kernel(k, arena)?;
            }
            Ok(self.loss.map_or(0.0, |at| *arena.at(at)))
        }
    }

    /// Runs `rows` on `0..count`, split over the threads if `split` is true.
    fn rows(&self, split: bool, count: usize, rows: impl Fn(usize, usize) + Sync) {
        // Another step on the same threads may be running. This one then
        // runs on its own.
        match self.pool.try_lock() {
            Ok(mut pool) if split => pool.run(count, &rows),
            _ => rows(0, count),
        }
    }

    unsafe fn kernel(&self, k: &Ready, arena: Arena) -> Result<(), IndexError> {
        let bad = AtomicBool::new(false);
        // SAFETY: the caller keeps the rules of `Step::run`, and the program
        // says which parts of a kernel are independent.
        match k {
            Ready::Loops(loops) => {
                for l in loops {
                    let parts = l.parts.unwrap_or(1);
                    // SAFETY: as above.
                    self.rows(l.parts.is_some(), parts, |lo, hi| unsafe {
                        let arena = &arena;
                        l.run(arena.0, lo, hi, &bad)
                    });
                }
            }
            // SAFETY: as above.
            Ready::Gemm(g, at) => unsafe { self.gemm(g, at, arena, &bad) },
            Ready::Conv(c, args, out) => {
                let split = c.work() >= self.min_flops;
                // SAFETY: the filters and the room lie in the arena, and the
                // threads start later.
                let tiled = unsafe {
                    let f = std::slice::from_raw_parts(arena.at(args[1]), c.elems()[1]);
                    let tiled = conv::tiled(c, f);
                    if tiled && c.of != ConvOf::Weight {
                        let room = arena.at(args[2]);
                        let room = std::slice::from_raw_parts_mut(room, c.room_elems());
                        conv::pack_filters(c, f, room);
                    }
                    tiled
                };
                let parts = conv::parts(c, tiled, self.threads);
                // SAFETY: as above.
                self.rows(split, parts, |lo, hi| unsafe {
                    let args = args.map(|at| arena.at::<f32>(at).cast_const());
                    conv::run(c, tiled, self.threads, args, arena.at(*out), (lo, hi))
                });
            }
        }
        match bad.into_inner() {
            true => Err(IndexError),
            false => Ok(()),
        }
    }

    unsafe fn gemm(&self, g: &Gemm, at: &Places, arena: Arena, bad: &AtomicBool) {
        // A dimension with a limit runs only as far as the cache is filled.
        let dim = |n: usize, limit: Option<u64>| match limit {
            // SAFETY: the limit is an i32 in the arena.
            Some(at) => (unsafe { *arena.at::<i32>(at) } as i64 + 1).clamp(0, n as i64) as usize,
            None => n,
        };
        // The matrix that batch `p` reads. An index is checked before its use.
        let picked = |p: usize| match (at.pick, &g.pick) {
            (Some(at), Some(pick)) => {
                // SAFETY: the indices lie in the arena.
                let x = unsafe { *arena.at::<i32>(at).add(p * pick.stride) };
                let good = x >= 0 && (x as usize) < pick.bound;
                if !good {
                    bad.store(true, Ordering::Relaxed);
                }
                if good { x as usize } else { 0 }
            }
            _ => p,
        };
        let kept = at.keep.map(|(at, table, first)| {
            // SAFETY: the caller of `Step::run` set it.
            let keep = unsafe { *arena.at::<Keep>(at) };
            let bound = g.pick.map_or(0, |pick| pick.bound);
            let mut ids: Vec<c_int> = (0..g.batch).map(|p| picked(p) as c_int).collect();
            ids.sort_unstable();
            ids.dedup();
            let (mut slot, mut turn) = (vec![0; bound], vec![0; ids.len()]);
            let n = ids.len() as c_int;
            let (table, first) = (table as c_int, first as c_int);
            // SAFETY: each has the room that `need` asks for.
            unsafe {
                let (slot, turn) = (slot.as_mut_ptr(), turn.as_mut_ptr());
                (keep.need)(keep.on, table, first, n, ids.as_ptr(), slot, turn);
            }
            Kept { keep, table, slot }
        });
        let batch = |p: usize| {
            let x = match &kept {
                Some(kept) => {
                    let (x, there) = kept.wait(picked(p));
                    if !there {
                        bad.store(true, Ordering::Relaxed);
                    }
                    x
                }
                None => picked(p),
            };
            // SAFETY: the operands of batch `p` lie in the arena.
            unsafe {
                Product {
                    ta: g.ta,
                    tb: g.tb,
                    m: g.m,
                    n: dim(g.n, at.n_limit),
                    k: dim(g.k, at.k_limit),
                    alpha: g.alpha,
                    beta: g.beta,
                    a: arena.at::<f32>(at.a).add(p * g.a.batch_stride),
                    lda: g.a.ld,
                    b: Mem {
                        dtype: g.b.dtype,
                        data: arena.at(at.b),
                        scales: arena.at(at.scales),
                    },
                    b_at: g.b.offset + x * g.b.batch_stride,
                    ldb: g.b.ld,
                    c: arena.at::<f32>(at.c).add(p * g.c.batch_stride),
                    ldc: g.c.ld,
                }
            }
        };
        // The next token of a sampler reads the weights once, so it waits on
        // memory and smaller products gain from threads.
        let min = match g.batch == 1 && g.m <= blas::FEW_ROWS && g.tb {
            true => self.min_flops / 16,
            false => self.min_flops,
        };
        let mut split = g.work() >= min;
        if g.batch == 1 {
            let product = batch(0);
            // A library with threads of its own runs the parts one by one.
            split &= !self.blas.is_some_and(|b| b.alone(&product));
            let threads = if split { self.threads } else { 1 };
            self.product(&product, threads, &|count, run| {
                self.rows(split, count, run)
            });
        } else {
            self.rows(split, g.batch, |lo, hi| {
                (lo..hi).for_each(|p| self.product(&batch(p), 1, &alone))
            });
        }
    }

    /// Computes a product that `gemm` made on `threads` threads, which `each`
    /// runs.
    fn product(&self, p: &Product, threads: usize, each: Each) {
        // SAFETY: the operands lie in the arena, and threads run different
        // parts of C.
        unsafe {
            match self.blas.filter(|b| b.takes(p)) {
                Some(blas) => {
                    let parts = blas.parts(p, threads);
                    each(parts, &|lo, hi| blas.run(p, parts, lo, hi));
                }
                None => p.run(threads, each),
            }
        }
    }
}

impl Ready {
    fn new(p: &KernelProgram, addr: &[u64], k: &Kernel, min_work: usize) -> Ready {
        let at = |b: frugl_sched::BufferId| addr[b.index()];
        let limit = |l: &Option<Limit>| l.map(|l| at(l.buf) + 4 * l.offset as u64);
        match &k.body {
            KernelBody::Loop(l) => Ready::Loops(Loops::of(p, addr, l, min_work)),
            KernelBody::Gemm(g) => {
                let (count, elems) = p.held(g.b.buf);
                let codes = match g.b.dtype.is_quantized() {
                    true => g.b.dtype.code_bytes(count * elems),
                    false => 0,
                };
                // What brings the experts lies before all of them.
                let start = p.host.iter().map(|&b| at(b)).min().unwrap_or(0);
                let keep = (p.keeps_experts())
                    .then(|| p.host.iter().position(|&b| b == g.b.buf))
                    .flatten()
                    .map(|t| (start - p.slots_bytes(), t, g.b.offset / elems));
                let mut g = g.clone();
                if keep.is_some() {
                    g.b.offset %= elems;
                }
                let places = Places {
                    a: at(g.a.buf) + 4 * g.a.offset as u64,
                    b: at(g.b.buf),
                    scales: at(g.b.buf) + codes,
                    c: at(g.c.buf) + 4 * g.c.offset as u64,
                    n_limit: limit(&g.n_limit),
                    k_limit: limit(&g.k_limit),
                    pick: g.pick.map(|i| at(i.buf) + 4 * i.offset as u64),
                    keep,
                };
                Ready::Gemm(Box::new(g), places)
            }
            KernelBody::Conv(c) => {
                let [a, b] = c.args.map(|(b, i)| at(b) + 4 * i as u64);
                let room = match c.of {
                    ConvOf::Weight => 0,
                    _ => at(c.room.expect("room for the packed filters")),
                };
                Ready::Conv(Box::new(c.clone()), [a, b, room], at(c.out))
            }
            KernelBody::Fetch(_) | KernelBody::Attention(_) | KernelBody::Masked(_) => {
                unreachable!("only a step for CUDA has these")
            }
        }
    }
}
