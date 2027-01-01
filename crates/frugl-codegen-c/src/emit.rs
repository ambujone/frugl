//! Emission of the model header and source.

use crate::c_ident;
use crate::expr::{element, inst, literal, reg_ty, storage_ty, store};
use frugl_ir::{BinaryOp, DType, Init, Origin, ReduceOp, UnaryOp};
use frugl_sched::{
    ALIGN, Access, Arena, BufKind, BufferId, Conv, ConvOf, DISK_ALIGN, Gemm, Inst, Kernel,
    KernelBody, KernelProgram, Layout, LoopNest, Masked, Matrix, Part, Pass, Reduction, SIDE,
    Store, bytes_on_disk, moves, parts_on_disk,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;

/// Bytes before the persistent arena. The first `int` is the step status.
const HEADER_BYTES: u64 = 64;

/// Outer loops with fewer element iterations than this stay serial.
const PARALLEL_MIN_WORK: usize = 1 << 15;

/// GEMMs and convolutions with fewer multiply-adds than this stay serial.
const PARALLEL_MIN_FLOPS: usize = 1 << 20;

/// The same for a GEMM with a bf16, q8 or q4 B, or with at most
/// [`FEW_ROWS`] rows of C. Its few rows of C, as for the next token of a
/// sampler, are dot products that wait on memory, so smaller ones gain
/// from threads.
const PARALLEL_MIN_BF16: usize = 1 << 16;

/// Stands for the name of a kernel's function in its text.
pub const NAME: &str = "k@";

/// Stands for the storage class of a kernel's function in its text.
const KIND: &str = "@KERNEL";

/// The arena offsets that a kernel's text reads from its argument `o_`, in
/// the order of their numbers there. With [`Model::on_chip`] the text has
/// them as numbers.
#[derive(Default)]
struct Offsets(Vec<u64>);

/// Where the weights of a model on a chip start, which are in flash and not
/// in the arena: an address that no arena has.
pub const FLASH: u64 = 1 << 62;

impl Offsets {
    /// The C address of the byte `at` of the arena, or of the flash.
    fn addr(&mut self, at: u64, on_chip: bool) -> String {
        if on_chip {
            return match at.checked_sub(FLASH) {
                Some(at) => format!("W_ + {at}"),
                None => format!("A_ + {at}"),
            };
        }
        self.0.push(at);
        format!("A_ + o_[{}]", self.0.len() - 1)
    }
}

/// The function that runs the loops of a loop kernel.
struct Loops {
    /// Its parameters for the kernel's buffers.
    params: Vec<String>,
    /// What a caller with the arena `A_` and the offsets `o_` passes for
    /// them.
    args: Vec<String>,
    body: String,
}

/// The pointers of a loop kernel: one `b{k}` per buffer, in order of first
/// use, so that kernels which run the same loops name them alike.
struct Ptrs {
    /// The buffer, the element that the pointer is at and whether the
    /// kernel stores to it.
    list: Vec<(BufferId, usize, bool)>,
}

impl Ptrs {
    fn new(p: &KernelProgram, l: &LoopNest) -> Ptrs {
        let mut list: Vec<(BufferId, Vec<isize>, bool)> = Vec::new();
        let mut add = |a: &Access, written: bool| match list.iter_mut().find(|e| e.0 == a.buf) {
            Some(e) => {
                e.1.push(a.offset);
                e.2 |= written;
            }
            None => list.push((a.buf, vec![a.offset], written)),
        };
        for pass in &l.passes {
            for (_, inst) in &pass.insts {
                if let Inst::Load(a) = inst {
                    add(a, false);
                }
            }
            for st in &pass.stores {
                add(&st.access, true);
            }
        }
        // A pointer is at the offset that all accesses of its buffer have,
        // which is often a layer's part of a param, so the text does not
        // name the layer. A quantized element is found from its index in
        // the buffer, so that pointer stays at the start.
        let first = |b: BufferId, offsets: &[isize]| {
            let same = offsets.iter().all(|&o| o == offsets[0] && o > 0);
            match same && !p.buffer(b).dtype.is_quantized() {
                true => offsets[0] as usize,
                false => 0,
            }
        };
        let list = (list.iter())
            .map(|(b, offsets, written)| (*b, first(*b, offsets), *written))
            .collect();
        Ptrs { list }
    }

    /// `a` from its pointer.
    fn local(&self, a: &Access) -> Access {
        let k = self.list.iter().position(|e| e.0 == a.buf).unwrap();
        Access {
            buf: BufferId(k as u32),
            offset: a.offset - self.list[k].1 as isize,
            ..a.clone()
        }
    }
}

/// What the models of one library share, so that the C compiler has less to
/// compile and the library starts one set of threads.
#[derive(Default)]
pub struct Shared {
    /// The thread pool, which the first model that needs one defines.
    pool: Option<String>,
    /// The name of the function of each kernel text so far.
    functions: HashMap<String, String>,
}

/// `FRUGL_F32_DOT_ROWS` of `frugl_rt.h`.
const FEW_ROWS: usize = 8;

pub struct Model<'a> {
    p: &'a KernelProgram,
    layout: &'a Layout,
    name: &'a str,
    /// Kernels left out and run by `<name>_external`.
    external: &'a [bool],
    /// Whether the step calls the function that `<name>_watch` was given.
    pub watched: bool,
    persistent_base: u64,
    transient_base: u64,
    /// Where each buffer of a model on a chip is, in RAM or from [`FLASH`]
    /// on.
    on_chip: Option<Vec<u64>>,
    /// Split every kernel over the thread pool that can be split, however
    /// little work it has.
    pub threads: bool,
}

fn dtype_enum(d: DType) -> &'static str {
    match d {
        DType::F32 => "FRUGL_F32",
        DType::BF16 => "FRUGL_BF16",
        DType::F16 => "FRUGL_F16",
        DType::I32 => "FRUGL_I32",
        DType::I8 => "FRUGL_I8",
        DType::Bool => "FRUGL_BOOL",
        DType::Q8 => "FRUGL_Q8",
        DType::Q4 => "FRUGL_Q4",
        DType::Ternary => "FRUGL_TERNARY",
    }
}

/// Text safe to put inside a C comment or string literal.
pub fn comment_safe(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_graphic() && c != '\\' && c != '"' || c == ' ' {
                c
            } else {
                '?'
            }
        })
        .collect::<String>()
        .replace("*/", "*?")
}

fn describe(o: &Origin) -> String {
    let scope = if o.scope.is_empty() { "-" } else { &o.scope };
    let mut s = format!("{} ({})", comment_safe(scope), o.phase.name());
    if let Some(l) = o.layer {
        write!(s, " layer {l}").unwrap();
    }
    s
}

impl<'a> Model<'a> {
    pub fn new(
        p: &'a KernelProgram,
        layout: &'a Layout,
        name: &'a str,
        external: &'a [bool],
    ) -> Model<'a> {
        let persistent_base = HEADER_BYTES;
        let transient_base = persistent_base + layout.persistent_bytes.div_ceil(ALIGN) * ALIGN;
        Model {
            p,
            layout,
            name,
            external,
            watched: false,
            persistent_base,
            transient_base,
            on_chip: None,
            threads: false,
        }
    }

    pub fn arena_bytes(&self) -> u64 {
        match self.layout.host_bytes {
            0 => self.transient_base + self.layout.transient_bytes,
            n => self.host_base() + n,
        }
    }

    /// Where the params that wait in host memory start.
    fn host_base(&self) -> u64 {
        let end = self.transient_base + self.layout.transient_bytes;
        let end = end.next_multiple_of(ALIGN) + self.p.slots_bytes();
        end.max(self.layout.host_at)
    }

    /// Byte offset of a buffer from the start of the arena.
    pub fn addr(&self, b: BufferId) -> u64 {
        if let Some(at) = &self.on_chip {
            return at[b.index()];
        }
        match self.layout.of(b) {
            (Arena::Persistent, off) => self.persistent_base + off,
            (Arena::Transient, off) => self.transient_base + off,
            (Arena::Host, off) => self.host_base() + off,
        }
    }

    /// The C of the byte `n` of the arena, which `at` may number.
    fn at(&self, at: &mut Offsets, n: u64) -> String {
        at.addr(n, self.on_chip.is_some())
    }

    /// How many outputs the sums of `l` run abreast: see [`abreast`]. A chip
    /// has no SIMD to gain from it and little stack.
    fn abreast(&self, l: &LoopNest) -> Option<usize> {
        abreast(l).filter(|_| self.on_chip.is_none())
    }

    /// The loop of `l` whose iterations the thread pool splits and how many
    /// it has: the first independent outer loop with more than one. The
    /// model that reads a prompt has one row, so its first loop has one
    /// iteration. The tokens of that row are then split: they are the next
    /// outer loop, or an inner loop of a kernel with one pass and no
    /// reduction if no iteration reads what another one stores. The last
    /// inner loop is never split: compilers vectorize it only with the
    /// bounds it has without threads. A nest that computes several outputs
    /// at the same time is the one with joined loops and the pool splits
    /// its blocks of outputs.
    fn split_loop(&self, l: &LoopNest) -> Option<(usize, usize)> {
        // The loops as `loop_nest` writes them.
        let joined = abreast(l).map(|_| joined(l));
        let l = joined.as_ref().unwrap_or(l);
        let independent = l.outer.len().saturating_sub(l.ordered);
        if let Some(k) = l.outer[..independent].iter().position(|&n| n > 1) {
            // A block of the last loop is as many outputs as it computes
            // at once.
            let block = abreast(l).filter(|_| k + 1 == l.outer.len());
            let rows = l.outer[k] / block.unwrap_or(1);
            // A put may store one element on several iterations of its
            // axis, and the last one has to win. A later loop is split
            // only if every such store moves with it.
            let moves =
                |s: &frugl_sched::Store| s.access.index.is_none() || s.access.strides[k] != 0;
            let apart = k == 0 || l.passes.iter().all(|p| p.stores.iter().all(moves));
            return (l.parallel && apart && rows > 1).then_some((k, rows));
        }
        let [pass] = &l.passes[..] else { return None };
        let k = (pass.inner.iter().position(|&n| n > 1)).filter(|k| k + 1 < pass.inner.len())?;
        let addr: Vec<u64> = (0..self.p.buffers.len())
            .map(|b| self.addr(BufferId(b as u32)))
            .collect();
        let alone = l.outer.iter().all(|&n| n == 1) && pass.reductions.is_empty();
        (alone && self.p.splits(&addr, l, false)).then_some((l.outer.len() + k, pass.inner[k]))
    }

    /// The number of rows of `k` to split over the thread pool, if it has
    /// enough work: the iterations of the loop of [`Model::split_loop`] in a
    /// loop kernel, or the batches of a GEMM.
    fn parallel_rows(&self, k: &Kernel) -> Option<usize> {
        match &k.body {
            KernelBody::Loop(l) => {
                let work = l.outer.iter().product::<usize>()
                    * l.passes
                        .iter()
                        .map(|p| p.inner.iter().product::<usize>())
                        .sum::<usize>();
                let (_, rows) = self.split_loop(l)?;
                (self.threads || work >= PARALLEL_MIN_WORK).then_some(rows)
            }
            KernelBody::Gemm(g) => {
                let enough = self.threads || g.work() >= PARALLEL_MIN_FLOPS;
                (g.batch > 1 && g.pick.is_none() && enough).then_some(g.batch)
            }
            // It splits its own work.
            KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => None,
        }
    }

    /// Whether `g` has enough work to split it over the thread pool itself:
    /// a single GEMM its tiles and a batch of them that pick their B the
    /// matrices that they read.
    fn parallel_tiles(&self, g: &Gemm) -> bool {
        let min = match g.b.dtype {
            DType::BF16 | DType::Q8 | DType::Q4 | DType::Ternary => PARALLEL_MIN_BF16,
            _ if few_rows(g) => PARALLEL_MIN_BF16,
            _ => PARALLEL_MIN_FLOPS,
        };
        (g.batch == 1 || g.pick.is_some()) && (self.threads || g.work() >= min)
    }

    /// Whether `c` has enough work to split it over the thread pool.
    fn parallel_conv(&self, c: &Conv) -> bool {
        self.threads || c.work() >= PARALLEL_MIN_FLOPS
    }

    /// Parameter names of the typed step function, one per input then one
    /// per scalar. The prefix keeps them apart from keywords, macros such as
    /// `NAN` and the function's own names.
    fn arg_names(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        self.p
            .inputs
            .iter()
            .chain(&self.p.scalars)
            .map(|&b| {
                let mut n = format!("in_{}", c_ident(&self.p.buffer(b).name));
                while !seen.insert(n.clone()) {
                    n.push('0');
                }
                n
            })
            .collect()
    }

    fn step_signature(&self) -> String {
        let names = self.arg_names();
        let mut s = format!("float {}_step({}_model *model", self.name, self.name);
        for (i, &b) in self.p.inputs.iter().enumerate() {
            let d = self.p.buffer(b).dtype;
            write!(s, ", const {} *{}", storage_ty(d), names[i]).unwrap();
        }
        for i in 0..self.p.scalars.len() {
            write!(s, ", float {}", names[self.p.inputs.len() + i]).unwrap();
        }
        s.push(')');
        s
    }

    /// The output returned by the step: one named `loss` holding one f32.
    fn loss(&self) -> Option<BufferId> {
        self.p
            .outputs
            .iter()
            .find(|(n, b)| {
                let b = self.p.buffer(*b);
                n == "loss" && b.dtype == DType::F32 && b.elems == 1
            })
            .map(|(_, b)| *b)
    }

    pub fn header(&self) -> String {
        let n = self.name;
        let up = n.to_ascii_uppercase();
        let mut s = String::new();
        let w = &mut s;
        writeln!(w, "/* {n}.h: generated by frugl. Do not edit. */").unwrap();
        writeln!(w, "#ifndef {up}_H\n#define {up}_H\n").unwrap();
        writeln!(w, "#include \"frugl_rt.h\"\n").unwrap();
        writeln!(
            w,
            "/* The model is its arena: {n}_create() takes {n}_arena_bytes() bytes,\n   aligned to at least 16 bytes, and returns the same address. */"
        )
        .unwrap();
        writeln!(w, "typedef struct {n}_model {n}_model;\n").unwrap();
        writeln!(
            w,
            "#define {up}_ARENA_BYTES ((size_t){})",
            self.arena_bytes()
        )
        .unwrap();
        writeln!(
            w,
            "#define {up}_PERSISTENT_BYTES ((size_t){})",
            self.layout.persistent_bytes
        )
        .unwrap();
        writeln!(
            w,
            "#define {up}_TRANSIENT_BYTES ((size_t){})",
            self.layout.transient_bytes
        )
        .unwrap();
        writeln!(w, "#define {up}_NUM_INPUTS {}", self.p.inputs.len()).unwrap();
        writeln!(w, "#define {up}_NUM_SCALARS {}", self.p.scalars.len()).unwrap();
        writeln!(w, "#define {up}_NUM_OUTPUTS {}", self.p.outputs.len()).unwrap();
        writeln!(
            w,
            "#define {up}_NUM_PERSISTENT {}\n",
            self.p.persistent.len()
        )
        .unwrap();
        writeln!(
            w,
            "/* Tables in declaration order, each ending with a zero entry. */"
        )
        .unwrap();
        writeln!(w, "extern const frugl_tensor_info {n}_inputs[];").unwrap();
        writeln!(w, "extern const char *const {n}_scalars[];").unwrap();
        writeln!(w, "extern const frugl_tensor_info {n}_outputs[];").unwrap();
        writeln!(w, "extern const frugl_tensor_info {n}_persistent[];\n").unwrap();
        writeln!(w, "size_t {n}_arena_bytes(void);").unwrap();
        writeln!(
            w,
            "/* Clears the arena's header and initializes params and optimizer\n   state. normal() draws from a generator seeded with `seed`. */"
        )
        .unwrap();
        writeln!(w, "{n}_model *{n}_create(void *arena, uint64_t seed);").unwrap();
        writeln!(
            w,
            "/* As {n}_create, but leaves params and optimizer state as they are\n   in the arena, for a caller that sets them all before the first step\n   or for a model that shares the arena with another one. Only the step\n   status is cleared: the rest of the arena's header is the backend's,\n   and must be zero in an arena that no model has used. */"
        )
        .unwrap();
        writeln!(w, "{n}_model *{n}_create_uninit(void *arena);").unwrap();
        let ret = if self.loss().is_some() {
            "the output `loss`"
        } else {
            "0"
        };
        writeln!(
            w,
            "/* Runs one training step and returns {ret}, or NAN if the step\n   failed (see {n}_error). */"
        )
        .unwrap();
        writeln!(w, "{};", self.step_signature()).unwrap();
        writeln!(
            w,
            "/* As {n}_step, with inputs and scalars passed as arrays. */"
        )
        .unwrap();
        writeln!(
            w,
            "float {n}_step_v({n}_model *model, const void *const *inputs, const float *scalars);"
        )
        .unwrap();
        writeln!(w, "/* FRUGL_OK, or the error of the last step. */").unwrap();
        writeln!(w, "int {n}_error(const {n}_model *model);").unwrap();
        writeln!(
            w,
            "/* Output i of the last step, valid until the next step, or NULL. */"
        )
        .unwrap();
        writeln!(w, "const void *{n}_output(const {n}_model *model, int i);").unwrap();
        writeln!(w, "/* Storage of persistent tensor i, or NULL. */").unwrap();
        writeln!(w, "void *{n}_persistent_data({n}_model *model, int i);").unwrap();
        writeln!(
            w,
            "/* Save or load all persistent tensors. Return 0 on success. */"
        )
        .unwrap();
        writeln!(w, "int {n}_save(const {n}_model *model, const char *path);").unwrap();
        writeln!(w, "int {n}_load({n}_model *model, const char *path);\n").unwrap();
        writeln!(w, "#endif").unwrap();
        s
    }

    /// `<name>.c` and, if `split` splits the kernels' functions into parts,
    /// the files of the parts after the first: `<name>_1.c`, `<name>_2.c`
    /// and so on, with `<name>_parts.h`, which declares what the files
    /// share. Kernels with the same text share one function, which each
    /// calls with its own offsets from the table `at_`. With `shared`, so do
    /// those of the models of a library that were emitted before, and the
    /// functions that its user does not call are left out.
    pub fn sources(
        &self,
        split: Option<usize>,
        mut shared: Option<&mut Shared>,
    ) -> Vec<(String, String)> {
        let n = self.name;
        let up = n.to_ascii_uppercase();
        let needs_pool = (self.p.kernels.iter().zip(self.external)).any(|(k, external)| {
            !external
                && (self.parallel_rows(k).is_some()
                    || matches!(&k.body, KernelBody::Gemm(g) if self.parallel_tiles(g))
                    || matches!(&k.body, KernelBody::Conv(c) if self.parallel_conv(c)))
        });
        let own_pool = format!("{n}_pool");
        let pool = match &mut shared {
            Some(s) if needs_pool => s.pool.get_or_insert(own_pool.clone()).clone(),
            _ => own_pool.clone(),
        };
        let kernels: Vec<(usize, String, Vec<u64>)> = (0..self.p.kernels.len())
            .filter(|&i| !self.external[i])
            .map(|i| {
                let (c, at) = self.kernel(&self.p.kernels[i], &pool);
                (i, c, at)
            })
            .collect();
        // The functions, each with the kernel that names it, its text and
        // the other kernels that it runs.
        let mut functions: Vec<(usize, &str, Vec<usize>)> = Vec::new();
        let mut seen: HashMap<&str, usize> = HashMap::new();
        // The functions of models before this one that it calls.
        let mut others: Vec<String> = Vec::new();
        // For each kernel the one that names its function, or the function
        // of a model before this one, and where its offsets start in `at_`.
        let mut calls = vec![(Ok(0), 0); self.p.kernels.len()];
        let mut offsets = 0;
        for (i, c, at) in &kernels {
            let start = offsets;
            offsets += at.len();
            if let Some(name) = shared.as_ref().and_then(|s| s.functions.get(c)) {
                if !others.contains(name) {
                    others.push(name.clone());
                }
                calls[*i] = (Err(name.clone()), start);
                continue;
            }
            let f = *seen.entry(c).or_insert_with(|| {
                functions.push((*i, c, Vec::new()));
                functions.len() - 1
            });
            if functions[f].0 != *i {
                functions[f].2.push(*i);
            }
            calls[*i] = (Ok(functions[f].0), start);
        }
        let sizes: Vec<(usize, usize)> = functions.iter().map(|f| (f.0, f.1.len())).collect();
        let parts = parts(&sizes, self.p.kernels.len(), split);
        // A function that another file calls has the model's name in its
        // own and is not static.
        let (kind, prefix) = match parts.len() == 1 && shared.is_none() {
            true => ("FRUGL_KERNEL", String::new()),
            false => ("FRUGL_SHARED_KERNEL", format!("{n}_")),
        };
        let named = |(f, at)| match f {
            Ok(k) => (format!("{prefix}k{k}"), at),
            Err(name) => (name, at),
        };
        let calls: Vec<(String, usize)> = calls.into_iter().map(named).collect();
        if let Some(shared) = &mut shared {
            for (i, c, _) in &functions {
                (shared.functions).insert(c.to_string(), format!("{prefix}k{i}"));
            }
        }
        let define = |w: &mut String, r: &Range<usize>| {
            for (i, c, also) in functions.iter().filter(|f| r.contains(&f.0)) {
                self.kernel_comment(w, [*i].into_iter().chain(also.iter().copied()));
                w.push_str(
                    &c.replace(KIND, kind)
                        .replace(NAME, &format!("{prefix}k{i}")),
                );
            }
        };
        let mut s = String::new();
        let w = &mut s;
        writeln!(w, "/* {n}.c: generated by frugl. Do not edit.").unwrap();
        writeln!(
            w,
            "   arena: header {HEADER_BYTES} B, persistent {} B at {}, transient {} B at {}, {} kernels */\n",
            self.layout.persistent_bytes,
            self.persistent_base,
            self.layout.transient_bytes,
            self.transient_base,
            self.p.kernels.len()
        )
        .unwrap();
        // Only a model with convolutions compiles their code.
        let conv = |k: &Arc<Kernel>| matches!(k.body, KernelBody::Conv(_));
        let conv = match self.p.kernels.iter().any(conv) {
            true => "#define FRUGL_CONV\n",
            false => "",
        };
        w.push_str(conv);
        match parts.len() {
            1 => writeln!(w, "#include \"{n}.h\"\n"),
            _ => writeln!(w, "#include \"{n}_parts.h\"\n"),
        }
        .unwrap();
        self.buffer_map(w);
        if shared.is_none() {
            self.init_tables(w);
        }
        if needs_pool && pool == own_pool {
            writeln!(w, "FRUGL_POOL({pool})\n").unwrap();
        } else if needs_pool && parts.len() == 1 {
            writeln!(w, "extern FRUGL_HIDDEN frugl_pool {pool};\n").unwrap();
        }
        define(w, &parts[0]);
        if !kernels.is_empty() {
            writeln!(
                w,
                "/* Where the buffers of each kernel are in the arena. */\nstatic const ptrdiff_t at_[] = {{"
            )
            .unwrap();
            for (i, _, at) in &kernels {
                let at: Vec<String> = at.iter().map(|a| a.to_string()).collect();
                writeln!(w, "    /* k{i} */ {},", at.join(", ")).unwrap();
            }
            writeln!(w, "}};\n").unwrap();
        }
        self.tables(w);
        match shared {
            None => self.create(w),
            Some(_) => self.create_uninit(w),
        }
        for name in &others {
            writeln!(w, "{kind} void {name}(uint8_t *A_, const ptrdiff_t *o_);").unwrap();
        }
        // A watched step calls `watch` after each kernel and a step on one of two
        // cards passes values between kernels, so they need the calls.
        let table =
            shared.is_some() && !calls.is_empty() && !self.watched && self.p.crossings().is_empty();
        self.step_v(w, &calls, parts.len() > 1, table);
        if shared.is_none() {
            self.step_typed(w);
        }
        self.accessors(w);
        if shared.is_none() {
            self.files(w);
        }
        let mut files = vec![(format!("{n}.c"), s)];
        if parts.len() == 1 {
            return files;
        }
        let mut h = String::new();
        let w = &mut h;
        writeln!(
            w,
            "/* {n}_parts.h: generated by frugl. Do not edit.\n   The kernels of {n}.c are split over {} files, which compile at the\n   same time. This declares what the files share. */\n",
            parts.len()
        )
        .unwrap();
        writeln!(w, "#ifndef {up}_PARTS_H\n#define {up}_PARTS_H\n").unwrap();
        writeln!(w, "#include \"{n}.h\"\n").unwrap();
        if needs_pool {
            writeln!(w, "extern FRUGL_HIDDEN frugl_pool {pool};\n").unwrap();
        }
        if self.external.contains(&true) {
            self.external_decl(w);
        }
        for (i, ..) in &functions {
            writeln!(
                w,
                "{kind} void {prefix}k{i}(uint8_t *A_, const ptrdiff_t *o_);"
            )
            .unwrap();
        }
        writeln!(w, "\n#endif").unwrap();
        files.insert(0, (format!("{n}_parts.h"), h));
        for (p, r) in parts.iter().enumerate().skip(1) {
            let mut s = String::new();
            let w = &mut s;
            writeln!(w, "/* {n}_{p}.c: generated by frugl. Do not edit. */\n").unwrap();
            w.push_str(conv);
            writeln!(w, "#include \"{n}_parts.h\"\n").unwrap();
            define(w, r);
            files.push((format!("{n}_{p}.c"), s));
        }
        files
    }

    /// The parts of the source that neither run kernels nor read the arena
    /// after `create`: the buffer map, the tables, `<name>_arena_bytes`,
    /// `<name>_create`, `<name>_create_uninit` and the typed `<name>_step`.
    pub fn host_source(&self) -> String {
        let mut s = String::new();
        let w = &mut s;
        self.buffer_map(w);
        self.init_tables(w);
        self.tables(w);
        self.create(w);
        self.step_typed(w);
        s
    }

    /// A comment listing where every buffer lives.
    fn buffer_map(&self, w: &mut String) {
        writeln!(w, "/* buffers:").unwrap();
        for (i, b) in self.p.buffers.iter().enumerate() {
            let id = BufferId(i as u32);
            let kind = match b.kind {
                BufKind::Param => "param",
                BufKind::State => "state",
                BufKind::Copy => "copy",
                BufKind::Input => "input",
                BufKind::Scalar => "scalar",
                BufKind::Temp => "temp",
            };
            writeln!(
                w,
                "   {id:<5} {:>10} {kind:<6} {} {}[{}] {}",
                self.addr(id),
                comment_safe(&b.name),
                b.dtype,
                b.elems,
                if b.kind == BufKind::Temp {
                    describe(&b.origin)
                } else {
                    String::new()
                }
            )
            .unwrap();
        }
        writeln!(w, "*/\n").unwrap();
    }

    /// Static arrays for `Init::Values`.
    fn init_tables(&self, w: &mut String) {
        for &b in &self.p.persistent {
            let buf = self.p.buffer(b);
            if let Some(Init::Values(v)) = &buf.init {
                // A quantized buffer is filled from f32 values.
                let dtype = match buf.dtype.is_quantized() {
                    true => DType::F32,
                    false => buf.dtype,
                };
                write!(
                    w,
                    "static const {} init_{}[{}] = {{",
                    storage_ty(dtype),
                    b.0,
                    v.len()
                )
                .unwrap();
                for (i, x) in v.iter().enumerate() {
                    if i % 8 == 0 {
                        w.push_str("\n   ");
                    }
                    write!(w, " {},", literal(*x, dtype)).unwrap();
                }
                writeln!(w, "\n}};\n").unwrap();
            }
        }
    }

    /// The comment before a function, with a line for each of the
    /// `kernels` that it runs.
    fn kernel_comment(&self, w: &mut String, kernels: impl Iterator<Item = usize>) {
        for i in kernels {
            let k = &self.p.kernels[i];
            let nodes: Vec<String> = k.nodes.iter().map(|n| n.to_string()).collect();
            writeln!(
                w,
                "/* k{i} {}: {}{}{} */",
                describe(&k.origin),
                comment_safe(&k.label),
                if nodes.is_empty() { "" } else { ", node " },
                nodes.join(" ")
            )
            .unwrap();
        }
    }

    /// The C of kernel `k` and the arena offsets that it takes in `o_`. The
    /// text names no place in the arena, so kernels that run the same loops
    /// on other buffers have the same text and share one function.
    /// [`NAME`] stands for the function's name and [`KIND`] for its
    /// storage class.
    ///
    /// The loops of a loop kernel are a function of their own, which gets
    /// the buffers as `restrict` parameters. Compilers then know that the
    /// buffers are apart, as they do for constant offsets in one arena, and
    /// vectorize the loops without checks.
    /// Its loops run on the threads of `pool`.
    fn kernel(&self, k: &Kernel, pool: &str) -> (String, Vec<u64>) {
        let (mut c, mut at) = (String::new(), Offsets::default());
        let w = &mut c;
        let rows = self.parallel_rows(k);
        // What the function that `frugl_parallel` runs starts with.
        let job = "    const frugl_rows_job *j_ = (const frugl_rows_job *)J_;\n    uint8_t *A_ = j_->A_;\n    const ptrdiff_t *o_ = j_->o_;";
        let rows_fn = format!(
            "FRUGL_KERNEL void {NAME}_rows(uint8_t *J_, ptrdiff_t lo, ptrdiff_t hi, int *status)\n{{\n{job}"
        );
        match &k.body {
            KernelBody::Loop(l) => {
                let loops = self.loop_nest(&mut at, l, rows.is_some());
                let (mut params, mut args) = (loops.params, loops.args);
                match (rows.is_some(), indexed(l)) {
                    (true, _) => {
                        params.extend(
                            ["ptrdiff_t lo", "ptrdiff_t hi", "int *status"].map(String::from),
                        );
                        args.extend(["lo", "hi", "status"].map(String::from));
                    }
                    (false, true) => {
                        params.push("int *status".into());
                        args.push("(int *)A_".into());
                    }
                    (false, false) => {}
                }
                writeln!(
                    w,
                    "FRUGL_KERNEL void {NAME}_loops({})\n{{\n{}}}\n",
                    params.join(", "),
                    loops.body
                )
                .unwrap();
                let call = format!("    {NAME}_loops({});", args.join(", "));
                match rows {
                    Some(_) => writeln!(w, "{rows_fn}\n{call}\n}}\n"),
                    None => writeln!(
                        w,
                        "{KIND} void {NAME}(uint8_t *A_, const ptrdiff_t *o_)\n{{\n{call}\n}}\n"
                    ),
                }
                .unwrap();
            }
            KernelBody::Gemm(g) => {
                match rows {
                    Some(_) => writeln!(w, "{rows_fn}"),
                    None => writeln!(
                        w,
                        "{KIND} void {NAME}(uint8_t *A_, const ptrdiff_t *o_)\n{{"
                    ),
                }
                .unwrap();
                self.gemm(w, &mut at, g, rows.is_some(), pool);
                writeln!(w, "}}\n").unwrap();
            }
            KernelBody::Fetch(_) | KernelBody::Attention(_) => {
                unreachable!("only a step for CUDA has these")
            }
            KernelBody::Masked(a) => {
                writeln!(
                    w,
                    "{KIND} void {NAME}(uint8_t *A_, const ptrdiff_t *o_)\n{{"
                )
                .unwrap();
                self.masked(w, &mut at, a);
                writeln!(w, "}}\n").unwrap();
            }
            KernelBody::Conv(c) => {
                let call = self.conv(&mut at, c, pool);
                writeln!(
                    w,
                    "{KIND} void {NAME}(uint8_t *A_, const ptrdiff_t *o_)\n{{\n    {call}\n}}\n"
                )
                .unwrap();
            }
        }
        if let Some(rows) = rows {
            writeln!(
                w,
                "{KIND} void {NAME}(uint8_t *A_, const ptrdiff_t *o_)\n{{\n    frugl_rows_job j_ = {{FRUGL_OK, A_, o_}};\n    frugl_parallel(&{pool}, {NAME}_rows, (uint8_t *)&j_, {rows});\n    if (j_.status != FRUGL_OK)\n        *(int *)A_ = j_.status;\n}}\n"
            )
            .unwrap();
        }
        (c, at.0)
    }

    /// Puts the buffers of a model that runs on a chip at `at`.
    pub fn on_chip(p: &'a KernelProgram, layout: &'a Layout, at: Vec<u64>) -> Model<'a> {
        Model {
            on_chip: Some(at),
            ..Model::new(p, layout, "", &[])
        }
    }

    /// The function that runs the loops of `k`, if it has some, with
    /// [`NAME`] for its name, and the statement that runs `k` on a chip.
    /// It names each place in memory as a number.
    pub fn chip_kernel(&self, k: &Kernel) -> (Option<String>, String) {
        let mut at = Offsets::default();
        match &k.body {
            KernelBody::Loop(l) => {
                let mut f = self.loop_nest(&mut at, l, false);
                if indexed(l) {
                    f.params.push("int *status".into());
                    f.args.push("(int *)A_".into());
                }
                let (params, args) = (f.params.join(", "), f.args.join(", "));
                (
                    Some(format!(
                        "FRUGL_KERNEL void {NAME}({params})\n{{\n{}}}\n",
                        f.body
                    )),
                    format!("    {NAME}({args});\n"),
                )
            }
            KernelBody::Gemm(g) => {
                let mut body = String::new();
                self.gemm(&mut body, &mut at, g, false, "");
                let body: String = body.lines().map(|l| format!("    {l}\n")).collect();
                (None, format!("    {{\n{body}    }}\n"))
            }
            _ => unreachable!("a chip runs loops and GEMMs"),
        }
    }

    /// The body of a GEMM kernel. With `rows`, the body of its rows
    /// function, which runs batches `lo` to `hi`. A single large GEMM
    /// splits its tiles over the thread pool instead.
    fn gemm(&self, w: &mut String, at: &mut Offsets, g: &Gemm, rows: bool, pool: &str) {
        let ptr =
            |w: &mut String, at: &mut Offsets, name: &str, c: bool, m: &frugl_sched::Matrix| {
                let q = if c { "const " } else { "" };
                let ty = storage_ty(m.dtype);
                let first = self.addr(m.buf) + (m.offset * m.dtype.size()) as u64;
                writeln!(
                    w,
                    "    {q}{ty} *{name} = ({q}{ty} *)({});",
                    self.at(at, first)
                )
                .unwrap();
            };
        ptr(w, at, "a", true, &g.a);
        let q = g.b.dtype;
        // With experts on the disk B starts at the first matrix that the memory
        // holds, and the runtime finds the one that a batch picks.
        let (count, elems) = self.p.held(g.b.buf);
        let kept = (self.p.keeps_experts())
            .then(|| self.p.host.iter().position(|&b| b == g.b.buf))
            .flatten();
        let mut first = 0;
        let mut g = std::borrow::Cow::Borrowed(g);
        if kept.is_some() {
            first = g.b.offset / elems;
            g.to_mut().b.offset %= elems;
        }
        let g = &*g;
        if q.is_quantized() {
            // The codes of B's first element and the scale of its block.
            let codes = self.addr(g.b.buf);
            let scales = codes + q.code_bytes(count * elems);
            writeln!(
                w,
                "    const uint8_t *b = (const uint8_t *)({});",
                self.at(at, codes + q.code_bytes(g.b.offset))
            )
            .unwrap();
            writeln!(
                w,
                "    const uint16_t *s = (const uint16_t *)({});",
                self.at(at, scales + q.scale_bytes(g.b.offset))
            )
            .unwrap();
        } else {
            ptr(w, at, "b", true, &g.b);
        }
        ptr(w, at, "c", false, &g.c);
        // A dimension with a limit runs only as far as the cache is filled.
        let mut dim = |name: &str, n: usize, l: &Option<frugl_sched::Limit>| match l {
            Some(l) => {
                let limit = self.at(at, self.addr(l.buf) + 4 * l.offset as u64);
                writeln!(
                    w,
                    "    int {name} = frugl_limit(*(const int32_t *)({limit}), {n});"
                )
                .unwrap();
                name.to_string()
            }
            None => n.to_string(),
        };
        let (n, k) = (dim("n_", g.n, &g.n_limit), dim("k_", g.k, &g.k_limit));
        // A B in bf16 or quantized has a GEMM of its own.
        let split = self.parallel_tiles(g);
        let pool = format!("&{pool}, ");
        let callee = match q {
            q if self.on_chip.is_some() => format!("frugl_gemm_{q}("),
            DType::BF16 if split => format!("frugl_sgemm_bf16_split({pool}"),
            DType::BF16 => "frugl_sgemm_bf16(".into(),
            q if q.is_quantized() => {
                let kind = kind_of(q) - 2;
                match split {
                    true => format!("frugl_sgemm_q_split({pool}{kind}, "),
                    false => format!("frugl_sgemm_q({kind}, "),
                }
            }
            _ if few_rows(g) && split => format!("frugl_sgemm_few_split({pool}"),
            _ if few_rows(g) => "frugl_sgemm_few(".into(),
            _ if split => format!("frugl_sgemm_split({pool}"),
            _ => "frugl_sgemm(".into(),
        };
        let call = |p: &str| {
            let step = |p: &str, stride: u64| {
                if p.is_empty() || stride == 0 {
                    String::new()
                } else {
                    format!(" + {p} * {stride}")
                }
            };
            let stride = |m: &frugl_sched::Matrix| step(p, m.batch_stride as u64);
            // B of a batch is its own matrix, or the one `x` picks.
            let bat = |stride: u64| step(if g.pick.is_some() { "x" } else { p }, stride);
            let b = match q.is_quantized() {
                true => format!(
                    "b{}, s{}",
                    bat(q.code_bytes(g.b.batch_stride)),
                    bat((g.b.batch_stride / q.block()) as u64)
                ),
                false => format!("b{}", bat(g.b.batch_stride as u64)),
            };
            format!(
                "{}{}, {}, {}, {}, {}, {}, a{}, {}, {b}, {}, {}, c{}, {});",
                callee,
                g.ta as u8,
                g.tb as u8,
                g.m,
                n,
                k,
                literal(g.alpha as f64, DType::F32),
                stride(&g.a),
                g.a.ld,
                g.b.ld,
                literal(g.beta as f64, DType::F32),
                stride(&g.c),
                g.c.ld
            )
        };
        if let Some(i) = &g.pick {
            // Each batch reads the matrix of B that its index picks.
            let ix = self.at(at, self.addr(i.buf) + 4 * i.offset as u64);
            writeln!(w, "    const int32_t *ix = (const int32_t *)({ix});").unwrap();
            if self.on_chip.is_some() {
                writeln!(w, "    int *status = (int *)A_;\n    ptrdiff_t p;").unwrap();
                writeln!(w, "    for (p = 0; p < {}; p++) {{", g.batch).unwrap();
                writeln!(
                    w,
                    "        ptrdiff_t x = frugl_index(status, ix[p * {}], {});",
                    i.stride, i.bound
                )
                .unwrap();
                if g.b.batch_stride == 0 {
                    // A table of one matrix still checks its index.
                    writeln!(w, "        (void)x;").unwrap();
                }
                writeln!(w, "        {}\n    }}", call("p")).unwrap();
                return;
            }
            let kind = kind_of(q);
            let s = if q.is_quantized() { "s" } else { "NULL" };
            let keep = match kept {
                Some(t) => {
                    let at = self.at(at, self.host_base() - ALIGN);
                    format!("(const frugl_keep *)({at}), {t}, {first}")
                }
                None => "NULL, 0, 0".into(),
            };
            writeln!(
                w,
                "    frugl_sgemm_picked({}, (int *)A_, {keep}, ix, {}, {}, {}, {kind}, {}, {}, {}, {n}, {k}, {}, a, {}, {}, b, {s}, {}, {}, {}, c, {}, {});",
                if split { pool.trim_end_matches(", ") } else { "NULL" },
                i.stride,
                i.bound,
                g.batch,
                g.ta as u8,
                g.tb as u8,
                g.m,
                literal(g.alpha as f64, DType::F32),
                g.a.batch_stride,
                g.a.ld,
                g.b.batch_stride,
                g.b.ld,
                literal(g.beta as f64, DType::F32),
                g.c.batch_stride,
                g.c.ld
            )
            .unwrap();
        } else if rows {
            writeln!(w, "    ptrdiff_t p;\n    (void)status;").unwrap();
            writeln!(w, "    for (p = lo; p < hi; p++)").unwrap();
            writeln!(w, "        {}", call("p")).unwrap();
        } else if g.batch == 1 {
            writeln!(w, "    {}", call("")).unwrap();
        } else {
            writeln!(w, "    ptrdiff_t p;").unwrap();
            writeln!(w, "    for (p = 0; p < {}; p++)", g.batch).unwrap();
            writeln!(w, "        {}", call("p")).unwrap();
        }
    }

    /// The C of a [`Masked`] kernel, for a shape that Metal refused. Each
    /// query, or each key, walks the tiles of the other side and stores no
    /// score.
    fn masked(&self, w: &mut String, at: &mut Offsets, a: &Masked) {
        let names: &[&str] = match a.part {
            Part::Values => &["mask", "any", "q", "k", "v", "to", "logs"],
            Part::Queries => &[
                "mask", "any", "q", "k", "v", "logs", "out", "grad", "dq", "sums",
            ],
            Part::Keys => &[
                "mask", "any", "q", "k", "v", "logs", "sums", "grad", "dk", "dv",
            ],
        };
        let matrices: Vec<&Matrix> = a
            .reads
            .iter()
            .chain(a.writes.iter().map(|x| &x.0))
            .collect();
        for (i, (name, m)) in names.iter().zip(&matrices).enumerate() {
            let q = if i >= a.reads.len() { "" } else { "const " };
            let ty = storage_ty(m.dtype);
            let first = self.addr(m.buf) + (m.offset * m.dtype.size()) as u64;
            writeln!(
                w,
                "    {q}{ty} *{name}_ = ({q}{ty} *)({});",
                self.at(at, first)
            )
            .unwrap();
        }
        let mut matrix = String::from("0");
        for (i, &(n, moves)) in a.batches.iter().enumerate() {
            let below: usize = a.batches[i + 1..].iter().map(|b| b.0).product();
            if n > 1 && moves != 0 {
                write!(matrix, " + p_ / {below} % {n} * {moves}").unwrap();
            }
        }
        let scale = literal(a.scale as f64, DType::F32);
        let load = |m: &Matrix, name: &str, idx: &str| match m.dtype {
            DType::F16 => format!("frugl_f16_load({name}_[{idx}])"),
            _ => format!("{name}_[{idx}]"),
        };
        let at_of = |m: &Matrix, p: &str, r: &str, c: &str| {
            format!("{p} * {} + ({r}) * {} + ({c})", m.batch_stride, m.ld)
        };
        let vars = match a.part {
            Part::Keys => "unsigned tile, t, j;",
            _ => "unsigned i_, key, tile, t, j;",
        };
        writeln!(w, "    ptrdiff_t p_;\n    {vars}").unwrap();
        writeln!(w, "    for (p_ = 0; p_ < {}; p_++) {{", a.batch).unwrap();
        writeln!(w, "        ptrdiff_t w_ = {matrix};").unwrap();
        match a.part {
            Part::Values => {
                let (q, key, v) = (&a.reads[2], &a.reads[3], &a.reads[4]);
                let (o, logs) = (&a.writes[0].0, &a.writes[1].0);
                writeln!(w, "        for (i_ = 0; i_ < {}; i_++) {{", a.m).unwrap();
                writeln!(
                    w,
                    "            float qv[{k}], ov[{n}], top = -INFINITY, sum = 0.0f;",
                    k = a.k,
                    n = a.n
                )
                .unwrap();
                writeln!(
                    w,
                    "            for (j = 0; j < {k}; j++)\n                qv[j] = {q_load};",
                    k = a.k,
                    q_load = load(q, "q", &at_of(q, "p_", "i_", "j"))
                )
                .unwrap();
                writeln!(
                    w,
                    "            for (j = 0; j < {n}; j++)\n                ov[j] = 0.0f;",
                    n = a.n
                )
                .unwrap();
                writeln!(
                    w,
                    "            for (tile = 0; tile < {tiles}; tile++) {{
                if (any_[(w_ * {high} + i_ / {SIDE}) * {wide} + tile] == 0.0f)
                    continue;
                for (t = 0; t < {SIDE}; t++) {{
                    key = tile * {SIDE} + t;
                    if (!mask_[{mask}])
                        continue;
                    float s = 0.0f;
                    for (j = 0; j < {k}; j++)
                        s = s + qv[j] * {k_load};
                    s = s * {scale};
                    top = s > top ? s : top;
                }}
            }}",
                    tiles = a.keys / SIDE,
                    high = a.m / SIDE,
                    wide = a.keys / SIDE,
                    mask = at_of(&a.reads[0], "w_", "i_", "key"),
                    k = a.k,
                    k_load = load(key, "k", &at_of(key, "p_", "key", "j")),
                )
                .unwrap();
                writeln!(
                    w,
                    "            if (top == -INFINITY) {{
                for (j = 0; j < {n}; j++) {{
                    float *d = to_ + {o_at};
                    *d = {add}0.0f;
                }}
                logs_[{logs}] = -INFINITY;
                continue;
            }}",
                    n = a.n,
                    o_at = at_of(o, "p_", "i_", "j"),
                    add = if a.writes[0].1 { "*d + " } else { "" },
                    logs = at_of(logs, "p_", "i_", "0"),
                )
                .unwrap();
                writeln!(
                    w,
                    "            for (tile = 0; tile < {tiles}; tile++) {{
                if (any_[(w_ * {high} + i_ / {SIDE}) * {wide} + tile] == 0.0f)
                    continue;
                for (t = 0; t < {SIDE}; t++) {{
                    key = tile * {SIDE} + t;
                    if (!mask_[{mask}])
                        continue;
                    float s = 0.0f;
                    for (j = 0; j < {k}; j++)
                        s = s + qv[j] * {k_load};
                    float p = frugl_expf(s * {scale} - top);
                    sum = sum + p;
                    for (j = 0; j < {n}; j++)
                        ov[j] = ov[j] + p * {v_load};
                }}
            }}
            for (j = 0; j < {n}; j++) {{
                float *d = to_ + {o_at};
                *d = {add}ov[j] / sum;
            }}
            logs_[{logs}] = top + frugl_logf(sum);
        }}",
                    tiles = a.keys / SIDE,
                    high = a.m / SIDE,
                    wide = a.keys / SIDE,
                    mask = at_of(&a.reads[0], "w_", "i_", "key"),
                    k = a.k,
                    n = a.n,
                    k_load = load(key, "k", &at_of(key, "p_", "key", "j")),
                    v_load = load(v, "v", &at_of(v, "p_", "key", "j")),
                    o_at = at_of(o, "p_", "i_", "j"),
                    add = if a.writes[0].1 { "*d + " } else { "" },
                    logs = at_of(logs, "p_", "i_", "0"),
                )
                .unwrap();
            }
            Part::Queries => {
                let (q, key, v) = (&a.reads[2], &a.reads[3], &a.reads[4]);
                let (logs, o, g) = (&a.reads[5], &a.reads[6], &a.reads[7]);
                let (dq, sums) = (&a.writes[0].0, &a.writes[1].0);
                writeln!(w, "        for (i_ = 0; i_ < {}; i_++) {{", a.m).unwrap();
                writeln!(
                    w,
                    "            float qv[{k}], gv[{n}], dqv[{k}], go = 0.0f;
            float L = logs_[{log}];
            for (j = 0; j < {k}; j++) {{
                qv[j] = {q_load};
                dqv[j] = 0.0f;
            }}
            for (j = 0; j < {n}; j++) {{
                gv[j] = grad_[{g_at}];
                go = go + gv[j] * out_[{o_at}];
            }}
            for (tile = 0; tile < {tiles}; tile++) {{
                if (any_[(w_ * {high} + i_ / {SIDE}) * {wide} + tile] == 0.0f)
                    continue;
                for (t = 0; t < {SIDE}; t++) {{
                    key = tile * {SIDE} + t;
                    if (!mask_[{mask}])
                        continue;
                    float s = 0.0f, gvdot = 0.0f;
                    for (j = 0; j < {k}; j++)
                        s = s + qv[j] * {k_load};
                    for (j = 0; j < {n}; j++)
                        gvdot = gvdot + gv[j] * {v_load};
                    float p = frugl_expf(s * {scale} - L);
                    float ds = p * (gvdot - go) * {scale};
                    for (j = 0; j < {k}; j++)
                        dqv[j] = dqv[j] + ds * {k_load};
                }}
            }}
            for (j = 0; j < {k}; j++) {{
                float *d = dq_ + {dq_at};
                *d = {add}dqv[j];
            }}
            sums_[{sum0}] = go;
            sums_[{sum1}] = 1.0f;
        }}",
                    k = a.k,
                    n = a.n,
                    log = at_of(logs, "p_", "i_", "0"),
                    q_load = load(q, "q", &at_of(q, "p_", "i_", "j")),
                    g_at = at_of(g, "p_", "i_", "j"),
                    o_at = at_of(o, "p_", "i_", "j"),
                    tiles = a.keys / SIDE,
                    high = a.m / SIDE,
                    wide = a.keys / SIDE,
                    mask = at_of(&a.reads[0], "w_", "i_", "key"),
                    k_load = load(key, "k", &at_of(key, "p_", "key", "j")),
                    v_load = load(v, "v", &at_of(v, "p_", "key", "j")),
                    dq_at = at_of(dq, "p_", "i_", "j"),
                    add = if a.writes[0].1 { "*d + " } else { "" },
                    sum0 = at_of(sums, "p_", "i_", "0"),
                    sum1 = at_of(sums, "p_", "i_", "1"),
                )
                .unwrap();
            }
            Part::Keys => {
                let (q, keym, v) = (&a.reads[2], &a.reads[3], &a.reads[4]);
                let (logs, sums, g) = (&a.reads[5], &a.reads[6], &a.reads[7]);
                let (dk, dv) = (&a.writes[0].0, &a.writes[1].0);
                writeln!(
                    w,
                    "        unsigned key_;\n        for (key_ = 0; key_ < {}; key_++) {{",
                    a.keys
                )
                .unwrap();
                writeln!(
                    w,
                    "            float kv[{k}], vv[{n}], dkv[{k}], dvv[{n}];
            for (j = 0; j < {k}; j++) {{
                kv[j] = {k_load};
                dkv[j] = 0.0f;
            }}
            for (j = 0; j < {n}; j++) {{
                vv[j] = {v_load};
                dvv[j] = 0.0f;
            }}
            for (tile = 0; tile < {tiles}; tile++) {{
                if (any_[(w_ * {high} + tile) * {wide} + key_ / {SIDE}] == 0.0f)
                    continue;
                for (t = 0; t < {SIDE}; t++) {{
                    unsigned i = tile * {SIDE} + t;
                    if (!mask_[{mask}])
                        continue;
                    float s = 0.0f, gvdot = 0.0f;
                    for (j = 0; j < {k}; j++)
                        s = s + {q_load} * kv[j];
                    for (j = 0; j < {n}; j++)
                        gvdot = gvdot + grad_[{g_at}] * vv[j];
                    float L = logs_[{log}];
                    float go = sums_[{sum}];
                    float p = frugl_expf(s * {scale} - L);
                    float ds = p * (gvdot - go) * {scale};
                    for (j = 0; j < {n}; j++)
                        dvv[j] = dvv[j] + p * grad_[{g_at}];
                    for (j = 0; j < {k}; j++)
                        dkv[j] = dkv[j] + ds * {q_load};
                }}
            }}
            for (j = 0; j < {k}; j++) {{
                float *d = dk_ + {dk_at};
                *d = {dk_add}dkv[j];
            }}
            for (j = 0; j < {n}; j++) {{
                float *d = dv_ + {dv_at};
                *d = {dv_add}dvv[j];
            }}
        }}",
                    k = a.k,
                    n = a.n,
                    k_load = load(keym, "k", &at_of(keym, "p_", "key_", "j")),
                    v_load = load(v, "v", &at_of(v, "p_", "key_", "j")),
                    tiles = a.m / SIDE,
                    high = a.m / SIDE,
                    wide = a.keys / SIDE,
                    mask = at_of(&a.reads[0], "w_", "i", "key_"),
                    q_load = load(q, "q", &at_of(q, "p_", "i", "j")),
                    g_at = at_of(g, "p_", "i", "j"),
                    log = at_of(logs, "p_", "i", "0"),
                    sum = at_of(sums, "p_", "i", "0"),
                    dk_at = at_of(dk, "p_", "key_", "j"),
                    dv_at = at_of(dv, "p_", "key_", "j"),
                    dk_add = if a.writes[0].1 { "*d + " } else { "" },
                    dv_add = if a.writes[1].1 { "*d + " } else { "" },
                )
                .unwrap();
            }
        }
        writeln!(w, "    }}").unwrap();
    }

    /// The call that runs `c`, on the thread pool if it has enough work.
    fn conv(&self, at: &mut Offsets, c: &Conv, pool: &str) -> String {
        let mut ptr = |b, i: usize| self.at(at, self.addr(b) + 4 * i as u64);
        let [a, b] = c
            .args
            .map(|(b, i)| format!("(const float *)({})", ptr(b, i)));
        let mut own = vec![format!("(float *)({})", ptr(c.out, 0))];
        own.extend(c.room.map(|b| format!("(float *)({})", ptr(b, 0))));
        let of = match c.of {
            ConvOf::Output => "frugl_conv2d",
            ConvOf::Input => "frugl_conv2d_input",
            ConvOf::Weight => "frugl_conv2d_weight",
        };
        let pool = match self.parallel_conv(c) {
            true => format!("&{pool}"),
            false => "NULL".into(),
        };
        let ([n, _, h, w], [o, ch, kh, kw]) = (c.x, c.w);
        format!(
            "{of}({pool}, {n}, {o}, {ch}, {kh}, {kw}, {h}, {w}, {}, {a}, {b},\n        {});",
            c.stride,
            own.join(", ")
        )
    }

    /// The loops of a loop kernel, as the body of a function that gets the
    /// kernel's buffers as parameters. With `rows`, the loop of
    /// [`Model::split_loop`] runs from the parameter `lo` to `hi`. Index
    /// errors go to the parameter `status`.
    fn loop_nest(&self, at: &mut Offsets, l: &LoopNest, rows: bool) -> Loops {
        let joined = self.abreast(l).map(|_| joined(l));
        let l = joined.as_ref().unwrap_or(l);
        let ptrs = Ptrs::new(self.p, l);
        let (mut params, mut args) = (Vec::new(), Vec::new());
        let mut body = String::new();
        let w = &mut body;
        // A kernel may write a buffer over the memory of one it reads, so
        // those pointers may alias. Buffers that share memory, directly or
        // through others, are at constant distances from one parameter
        // `g{j}`, which is at the lowest address of them. The others are
        // `restrict` parameters.
        let range = |b: BufferId| (self.addr(b), self.addr(b) + self.p.buffer(b).bytes());
        let overlap = |b: BufferId, o: BufferId| {
            let ((lo, hi), (olo, ohi)) = (range(b), range(o));
            o != b && lo < ohi && olo < hi
        };
        let group = |b: BufferId| {
            let mut all = vec![b];
            let mut next = 0;
            while let Some(&b) = all.get(next) {
                for &(o, ..) in &ptrs.list {
                    if overlap(b, o) && !all.contains(&o) {
                        all.push(o);
                    }
                }
                next += 1;
            }
            (all.len() > 1).then(|| all.into_iter().map(|b| self.addr(b)).min().unwrap())
        };
        let mut groups: Vec<u64> = Vec::new();
        for (k, &(b, first, written)) in ptrs.list.iter().enumerate() {
            let dtype = self.p.buffer(b).dtype;
            let ty = storage_ty(dtype);
            let q = if written { "" } else { "const " };
            let first = match first {
                0 => self.addr(b),
                n => self.addr(b) + (n * dtype.size()) as u64,
            };
            let Some(start) = group(b) else {
                params.push(format!("{q}{ty} *restrict b{k}"));
                args.push(format!("({q}{ty} *)({})", self.at(at, first)));
                continue;
            };
            let j = groups.iter().position(|&g| g == start).unwrap_or_else(|| {
                params.push(format!("uint8_t *g{}", groups.len()));
                args.push(self.at(at, start));
                groups.push(start);
                groups.len() - 1
            });
            match first - start {
                0 => writeln!(w, "    {q}{ty} *b{k} = ({q}{ty} *)g{j};"),
                d => writeln!(w, "    {q}{ty} *b{k} = ({q}{ty} *)(g{j} + {d});"),
            }
            .unwrap();
        }
        if rows && !indexed(l) {
            writeln!(w, "    (void)status;").unwrap();
        }

        let mut uses = vec![0usize; l.regs.len()];
        for pass in &l.passes {
            for (_, inst) in &pass.insts {
                match inst {
                    Inst::Load(a) => uses_of_access(a, &mut uses),
                    Inst::Unary(_, x) | Inst::Cast(x) => uses[x.index()] += 1,
                    Inst::Binary(_, x, y)
                    | Inst::Random {
                        run: x, step: y, ..
                    } => {
                        uses[x.index()] += 1;
                        uses[y.index()] += 1;
                    }
                    Inst::Select(c, x, y) => {
                        for r in [c, x, y] {
                            uses[r.index()] += 1;
                        }
                    }
                    Inst::Const(_) | Inst::Index(_) => {}
                }
            }
            for r in &pass.reductions {
                uses[r.value.index()] += 1;
            }
            for st in &pass.stores {
                uses[st.value.index()] += 1;
                uses_of_access(&st.access, &mut uses);
            }
        }

        let mut depth = 1;
        let ind = |d: usize| "    ".repeat(d);
        let abreast = self.abreast(l);
        let split = self.split_loop(l).filter(|_| rows).map(|(k, _)| k);
        let bounds = |k: usize, n: usize| match split == Some(k) {
            true => ("lo".to_string(), "hi".to_string()),
            false => ("0".to_string(), n.to_string()),
        };
        for (k, &d) in l.outer.iter().enumerate() {
            let (lo, hi) = bounds(k, d);
            if let Some(n) = abreast.filter(|_| k + 1 == l.outer.len()) {
                // The pool splits blocks of `n` outputs.
                let (lo, hi) = match split == Some(k) {
                    true => (format!("lo * {n}"), format!("hi * {n}")),
                    false => (lo, hi),
                };
                writeln!(
                    w,
                    "{}for (ptrdiff_t o{k} = {lo}; o{k} < {hi}; o{k} += {n}) {{",
                    ind(depth)
                )
                .unwrap();
                depth += 1;
                continue;
            }
            writeln!(
                w,
                "{}for (ptrdiff_t i{k} = {lo}; i{k} < {hi}; i{k}++) {{",
                ind(depth)
            )
            .unwrap();
            depth += 1;
        }
        let mut ix = 0;
        let mut passes = &l.passes[..];
        if let Some(n) = abreast {
            // The sums of the first pass, `n` outputs at a time, then for
            // each of these outputs the other passes.
            let k = l.outer.len() - 1;
            let pass = &passes[0];
            passes = &passes[1..];
            for red in &pass.reductions {
                writeln!(w, "{}float s{}[{n}] = {{0.0f}};", ind(depth), red.acc.0).unwrap();
            }
            let mut d = depth;
            for (j, &m) in pass.inner.iter().enumerate() {
                let i = l.outer.len() + j;
                writeln!(w, "{}for (ptrdiff_t i{i} = 0; i{i} < {m}; i{i}++)", ind(d)).unwrap();
                d += 1;
            }
            let each = format!("for (ptrdiff_t i{k} = o{k}; i{k} < o{k} + {n}; i{k}++) {{");
            // Only a loop of 8 is unrolled. A longer one uses SIMD.
            let unroll = if n == 8 { "FRUGL_UNROLL " } else { "" };
            writeln!(w, "{}{unroll}{each}", ind(d)).unwrap();
            let pad = ind(d + 1);
            let nl = l.outer.len() + pass.inner.len();
            for (r, i) in &pass.insts {
                let rhs = inst(self.p, &l.regs, *r, i, |a| {
                    self.access(w, &pad, &ptrs, a, nl, &mut ix)
                });
                writeln!(w, "{pad}{} r{} = {rhs};", reg_ty(l.regs[r.index()]), r.0).unwrap();
                if uses[r.index()] == 0 {
                    writeln!(w, "{pad}(void)r{};", r.0).unwrap();
                }
            }
            for red in &pass.reductions {
                let sum = format!("s{}[i{k} - o{k}]", red.acc.0);
                writeln!(w, "{pad}{sum} = {sum} + r{};", red.value.0).unwrap();
            }
            writeln!(w, "{}}}", ind(d)).unwrap();
            writeln!(w, "{}{each}", ind(depth)).unwrap();
            depth += 1;
            for red in &pass.reductions {
                let a = red.acc.0;
                writeln!(w, "{}float r{a} = s{a}[i{k} - o{k}];", ind(depth)).unwrap();
                if uses[red.acc.index()] == 0 {
                    writeln!(w, "{}(void)r{a};", ind(depth)).unwrap();
                }
            }
        }
        // `pi` is the number of a pass in the nest, also after a first
        // pass that ran above.
        let done = l.passes.len() - passes.len();
        for (pi, pass) in l.passes.iter().enumerate().skip(done) {
            let base = depth;
            // A chip has no SIMD to gain from it.
            let together = self.on_chip.is_none()
                && split.is_none_or(|s| s + 2 < l.outer.len() + pass.inner.len())
                && !pass.stores.iter().any(|s| group(s.access.buf).is_some())
                && adds_rows(self.p, pass);
            for red in &pass.reductions {
                let init = match red.op {
                    ReduceOp::Sum => "0.0f",
                    ReduceOp::Max => "-INFINITY",
                };
                if red.wide {
                    writeln!(w, "{}double w{} = 0.0;", ind(base), red.acc.0).unwrap();
                } else {
                    writeln!(w, "{}float r{} = {init};", ind(base), red.acc.0).unwrap();
                }
            }
            let nl = l.outer.len() + pass.inner.len();
            let mut d = base;
            if pass.inner.is_empty() {
                writeln!(w, "{}{{", ind(d)).unwrap();
                d += 1;
            }
            // A pass with a limit stops there. The zeros past it are
            // stored below, without computing them.
            // The function gets the limit as one more parameter.
            let limit = pass.limit.filter(|_| stops_at_limit(self.p, pass));
            let end = limit.map(|limit| {
                let n = pass.inner[0];
                params.push(format!("const int32_t *l{pi}"));
                let limit = self.addr(limit.buf) + 4 * limit.offset as u64;
                args.push(format!("(const int32_t *)({})", self.at(at, limit)));
                writeln!(w, "{}ptrdiff_t e{pi} = frugl_limit(*l{pi}, {n});", ind(d)).unwrap();
                // Without a filled position every place is NaN, as in the
                // interpreter.
                writeln!(w, "{}e{pi} = e{pi} == 0 ? {n} : e{pi};", ind(d)).unwrap();
                format!("e{pi}")
            });
            // A sum in order keeps a loop from using SIMD. Such a pass
            // computes FRUGL_CHUNK values of its last loop, which can use
            // SIMD. Then it reduces them in the same order.
            let chunked = self.on_chip.is_none() && chunked(l, pass);
            // A maximum does not depend on the order, so a pass that only
            // has those keeps FRUGL_CHUNK of them, one for each place in a
            // chunk. It reduces these after its loops. A row shorter than
            // a chunk uses only as many as it has values. The values of a
            // chunk have a loop of their own: GCC 13 makes no vector code
            // of one that also reads a mask of bytes and a maximum.
            let lanes = self.on_chip.is_none() && lanes(l, pass);
            let used = pass.inner.last().map_or(String::new(), |n| {
                format!("({n} < FRUGL_CHUNK ? {n} : FRUGL_CHUNK)")
            });
            for red in pass.reductions.iter().filter(|_| lanes) {
                let (pad, a, k) = (ind(base), red.acc.0, nl - 1);
                writeln!(w, "{pad}float m{a}[FRUGL_CHUNK];").unwrap();
                writeln!(w, "{pad}for (ptrdiff_t j{k} = 0; j{k} < {used}; j{k}++)").unwrap();
                writeln!(w, "{pad}    m{a}[j{k}] = -INFINITY;").unwrap();
            }
            for (j, &n) in pass.inner.iter().enumerate() {
                let k = l.outer.len() + j;
                if (chunked || lanes) && j + 1 == pass.inner.len() {
                    let pad = ind(d);
                    // The last chunk goes on past a limit, where the pass
                    // changes no reduction. With the size of the loop as
                    // its bound it runs as fast as without a limit.
                    let hi = end.clone().unwrap_or(n.to_string());
                    writeln!(
                        w,
                        "{pad}for (ptrdiff_t c{k} = 0; c{k} < {hi}; c{k} += FRUGL_CHUNK) {{"
                    )
                    .unwrap();
                    for red in &pass.reductions {
                        writeln!(w, "{pad}    float t{}[FRUGL_CHUNK];", red.acc.0).unwrap();
                    }
                    writeln!(
                        w,
                        "{pad}    ptrdiff_t n{k} = {n} - c{k} < FRUGL_CHUNK ? {n} - c{k} : FRUGL_CHUNK;"
                    )
                    .unwrap();
                    writeln!(
                        w,
                        "{pad}    for (ptrdiff_t i{k} = c{k}; i{k} < c{k} + n{k}; i{k}++) {{"
                    )
                    .unwrap();
                    d += 2;
                    continue;
                }
                let (lo, hi) = match &end {
                    Some(end) => ("0".to_string(), end.clone()),
                    None => bounds(k, n),
                };
                let (i, by) = match together && j + 2 == pass.inner.len() {
                    true => ("j", format!(" += {ROWS}")),
                    false => ("i", "++".into()),
                };
                writeln!(
                    w,
                    "{}for (ptrdiff_t {i}{k} = {lo}; {i}{k} < {hi}; {i}{k}{by}) {{",
                    ind(d)
                )
                .unwrap();
                d += 1;
            }
            if together {
                let (pad, k) = (ind(d), nl - 2);
                for (t, st) in pass.stores.iter().enumerate().filter(|s| s.1.accumulate) {
                    let at = element(&ptrs.local(&st.access), None);
                    writeln!(w, "{pad}float t{t} = {at};").unwrap();
                }
                writeln!(
                    w,
                    "{pad}FRUGL_UNROLL for (ptrdiff_t i{k} = j{k}; i{k} < j{k} + {ROWS}; i{k}++) {{"
                )
                .unwrap();
                d += 1;
            }
            let pad = ind(d);
            for (r, i) in &pass.insts {
                let rhs = match i {
                    // The GPU backends share `inst` and keep the functions
                    // of their libraries.
                    Inst::Unary(UnaryOp::Exp, x) => format!("frugl_expf(r{})", x.0),
                    Inst::Unary(UnaryOp::Log, x) => format!("frugl_logf(r{})", x.0),
                    Inst::Unary(UnaryOp::Sin, x) => format!("frugl_sinf(r{})", x.0),
                    Inst::Unary(UnaryOp::Cos, x) => format!("frugl_cosf(r{})", x.0),
                    _ => inst(self.p, &l.regs, *r, i, |a| {
                        self.access(w, &pad, &ptrs, a, nl, &mut ix)
                    }),
                };
                writeln!(w, "{pad}{} r{} = {rhs};", reg_ty(l.regs[r.index()]), r.0).unwrap();
                if uses[r.index()] == 0 {
                    writeln!(w, "{pad}(void)r{};", r.0).unwrap();
                }
            }
            // The number of the last loop, which a chunked pass has.
            let last = nl.saturating_sub(1);
            for red in &pass.reductions {
                let (a, v) = (red.acc.0, red.value.0);
                if chunked || lanes {
                    writeln!(w, "{pad}t{a}[i{last} - c{last}] = r{v};").unwrap();
                } else {
                    writeln!(w, "{pad}{}", reduce(red, &format!("r{v}"))).unwrap();
                }
            }
            for (t, st) in pass.stores.iter().enumerate() {
                let at = self.access(w, &pad, &ptrs, &st.access, nl, &mut ix);
                let v = store(self.p.buffer(st.access.buf).dtype, st.value);
                if st.accumulate && together {
                    writeln!(w, "{pad}t{t} = t{t} + {v};").unwrap();
                } else if st.accumulate {
                    writeln!(w, "{pad}{at} = {at} + {v};").unwrap();
                } else {
                    writeln!(w, "{pad}{at} = {v};").unwrap();
                }
            }
            if together {
                d -= 1;
                let pad = ind(d);
                writeln!(w, "{pad}}}").unwrap();
                for (t, st) in pass.stores.iter().enumerate().filter(|s| s.1.accumulate) {
                    let at = element(&ptrs.local(&st.access), None);
                    writeln!(w, "{pad}{at} = t{t};").unwrap();
                }
            }
            if chunked || lanes {
                d -= 1;
                let pad = ind(d);
                writeln!(w, "{pad}}}").unwrap();
                for red in &pass.reductions {
                    let a = red.acc.0;
                    let value = format!("t{a}[j{last}]");
                    let add = match lanes {
                        true => format!("m{a}[j{last}] = frugl_maxf(m{a}[j{last}], {value});"),
                        false => reduce(red, &value),
                    };
                    writeln!(
                        w,
                        "{pad}for (ptrdiff_t j{last} = 0; j{last} < n{last}; j{last}++)"
                    )
                    .unwrap();
                    writeln!(w, "{pad}    {add}").unwrap();
                }
            }
            while d > base {
                d -= 1;
                writeln!(w, "{}}}", ind(d)).unwrap();
            }
            for red in pass.reductions.iter().filter(|_| lanes) {
                let (pad, value) = (ind(base), format!("m{}[j{last}]", red.acc.0));
                writeln!(
                    w,
                    "{pad}for (ptrdiff_t j{last} = 0; j{last} < {used}; j{last}++)"
                )
                .unwrap();
                writeln!(w, "{pad}    {}", reduce(red, &value)).unwrap();
            }
            if let Some(end) = end {
                // Later passes that all stop at the same limit read nothing
                // past it, and the last one that stores a place stores its
                // zeros.
                let rest = &l.passes[pi + 1..];
                let stop = (rest.iter()).all(|q| (q.limit, &q.inner) == (pass.limit, &pass.inner));
                let later = |a: &Access| {
                    stop && rest.iter().flat_map(|q| &q.stores).any(|s| s.access == *a)
                };
                let zeros: Vec<_> = (pass.stores.iter())
                    .filter(|s| !later(&s.access))
                    .map(|s| element(&ptrs.local(&s.access), None))
                    .collect();
                if !zeros.is_empty() {
                    let (k, n) = (l.outer.len(), pass.inner[0]);
                    writeln!(
                        w,
                        "{}for (ptrdiff_t i{k} = {end}; i{k} < {n}; i{k}++) {{",
                        ind(base)
                    )
                    .unwrap();
                    for at in zeros {
                        writeln!(w, "{}{at} = 0.0f;", ind(base + 1)).unwrap();
                    }
                    writeln!(w, "{}}}", ind(base)).unwrap();
                }
            }
            for red in &pass.reductions {
                if red.wide {
                    let a = red.acc.0;
                    writeln!(w, "{}float r{a} = (float)w{a};", ind(base)).unwrap();
                }
                if uses[red.acc.index()] == 0 {
                    writeln!(w, "{}(void)r{};", ind(base), red.acc.0).unwrap();
                }
            }
        }
        while depth > 1 {
            depth -= 1;
            writeln!(w, "{}}}", ind(depth)).unwrap();
        }
        Loops { params, args, body }
    }

    /// The C lvalue of an access. A runtime index is first checked into a
    /// local `xN` on its own line.
    fn access(
        &self,
        w: &mut String,
        pad: &str,
        ptrs: &Ptrs,
        a: &Access,
        nloops: usize,
        ix: &mut usize,
    ) -> String {
        assert_eq!(a.strides.len(), nloops, "access strides match the loops");
        let a = &ptrs.local(a);
        let Some(idx) = &a.index else {
            return element(a, None);
        };
        writeln!(
            w,
            "{pad}ptrdiff_t x{ix} = frugl_index(status, r{}, {});",
            idx.reg.0, idx.bound
        )
        .unwrap();
        let at = element(a, Some(&format!("x{ix}")));
        *ix += 1;
        at
    }

    fn tables(&self, w: &mut String) {
        let n = self.name;
        let info =
            |w: &mut String, table: &str, bufs: &mut dyn Iterator<Item = (String, BufferId)>| {
                writeln!(w, "const frugl_tensor_info {n}_{table}[] = {{").unwrap();
                for (name, b) in bufs {
                    let buf = self.p.buffer(b);
                    writeln!(
                        w,
                        "    {{\"{}\", {}, {}, {}}},",
                        comment_safe(&name),
                        dtype_enum(buf.dtype),
                        buf.elems,
                        buf.bytes()
                    )
                    .unwrap();
                }
                writeln!(w, "    {{0, 0, 0, 0}}\n}};\n").unwrap();
            };
        let named = |ids: &[BufferId]| -> Vec<(String, BufferId)> {
            ids.iter()
                .map(|&b| (self.p.buffer(b).name.clone(), b))
                .collect()
        };
        info(w, "inputs", &mut named(&self.p.inputs).into_iter());
        writeln!(w, "const char *const {n}_scalars[] = {{").unwrap();
        for &b in &self.p.scalars {
            writeln!(w, "    \"{}\",", comment_safe(&self.p.buffer(b).name)).unwrap();
        }
        writeln!(w, "    0\n}};\n").unwrap();
        info(w, "outputs", &mut self.p.outputs.iter().cloned());
        info(w, "persistent", &mut named(&self.p.persistent).into_iter());
        let offsets = |w: &mut String, table: &str, ids: &mut dyn Iterator<Item = BufferId>| {
            write!(w, "static const size_t {table}_offset[] = {{").unwrap();
            for b in ids {
                write!(w, "{}, ", self.addr(b)).unwrap();
            }
            writeln!(w, "0}};").unwrap();
        };
        offsets(w, "output", &mut self.p.outputs.iter().map(|o| o.1));
        offsets(w, "persistent", &mut self.p.persistent.iter().copied());
        let bytes = format!("{}_ARENA_BYTES", n.to_ascii_uppercase());
        writeln!(
            w,
            "\nsize_t {n}_arena_bytes(void)\n{{\n    return {bytes};\n}}\n"
        )
        .unwrap();
    }

    /// `<name>_create_uninit`, for a caller that fills the arena.
    fn create_uninit(&self, w: &mut String) {
        let n = self.name;
        writeln!(
            w,
            "{n}_model *{n}_create_uninit(void *arena)\n{{\n    *(int *)arena = 0;\n    return ({n}_model *)arena;\n}}\n"
        )
        .unwrap();
    }

    /// `<name>_create_uninit` and `<name>_create`.
    fn create(&self, w: &mut String) {
        let n = self.name;
        let mut body = String::new();
        let mut rng = false;
        for &b in &self.p.persistent {
            let buf = self.p.buffer(b);
            let (ty, at) = (storage_ty(buf.dtype), self.addr(b));
            let dst = format!("(({ty} *)(A_ + {at}))");
            let fill = |v: &str| {
                format!(
                    "    for (i = 0; i < {}; i++)\n        {dst}[i] = {v};\n",
                    buf.elems
                )
            };
            let init = buf.init.as_ref().expect("persistent buffers have an init");
            if buf.dtype.is_quantized() {
                // Quantized a block of f32 values at a time.
                let x = match init {
                    Init::Zeros => "0.0f".to_string(),
                    Init::Fill(v) => literal(*v, DType::F32),
                    Init::Values(_) => format!("init_{}[i + j_]", b.0),
                    Init::Normal { std } => {
                        rng = true;
                        format!("(float)(frugl_rng_normal(&rng) * {std:?})")
                    }
                };
                writeln!(body, "    /* {} */", comment_safe(&buf.name)).unwrap();
                let (block, store) = match buf.dtype {
                    DType::Ternary => ("FRUGL_TERNARY_BLOCK", "frugl_ternary_store("),
                    DType::Q4 => ("FRUGL_QBLOCK", "frugl_q_store(1, "),
                    _ => ("FRUGL_QBLOCK", "frugl_q_store(0, "),
                };
                writeln!(
                    body,
                    "    for (i = 0; i < {}; i += {block}) {{
        float x_[{block}];
        int j_;
        for (j_ = 0; j_ < {block}; j_++)
            x_[j_] = {x};
        {store}x_, A_ + {at}, {}, i);
    }}",
                    buf.elems,
                    buf.dtype.code_bytes(buf.elems)
                )
                .unwrap();
                continue;
            }
            // Most buffers are f32. A call fills one, so the compiler does
            // not build the same loop for every param and state.
            let call =
                |f: &str, v: &str| format!("    {f}((float *)(A_ + {at}), {}, {v});\n", buf.elems);
            let f32 = buf.dtype == DType::F32;
            let text = match init {
                Init::Zeros if f32 => call("fill_", "0.0f"),
                Init::Fill(v) if f32 => call("fill_", &literal(*v, DType::F32)),
                Init::Zeros => fill(&literal(0.0, buf.dtype)),
                Init::Fill(v) => fill(&literal(*v, buf.dtype)),
                Init::Values(_) => {
                    format!("    memcpy(A_ + {at}, init_{}, {});\n", b.0, buf.bytes())
                }
                Init::Normal { std } if f32 => {
                    rng = true;
                    call("fill_normal_", &format!("&rng, {std:?}"))
                }
                Init::Normal { std } => {
                    rng = true;
                    let v = format!("frugl_rng_normal(&rng) * {std:?}");
                    fill(&match buf.dtype {
                        DType::F32 => format!("(float)({v})"),
                        DType::BF16 => format!("frugl_bf16_store((float)({v}))"),
                        DType::F16 => format!("frugl_f16_store((float)({v}))"),
                        DType::I32 => format!("frugl_f2i((float)({v}))"),
                        DType::I8 => format!("frugl_i8_store((float)({v}))"),
                        _ => format!("(float)({v}) != 0.0f"),
                    })
                }
            };
            writeln!(body, "    /* {} */", comment_safe(&buf.name)).unwrap();
            body.push_str(&text);
        }
        // They stay functions, so each is compiled once.
        if body.contains("    fill_(") {
            writeln!(
                w,
                "/* Sets the n values at x to v. */\nFRUGL_KERNEL void fill_(float *x, ptrdiff_t n, float v)\n{{\n    ptrdiff_t i;\n    for (i = 0; i < n; i++)\n        x[i] = v;\n}}\n"
            )
            .unwrap();
        }
        if body.contains("    fill_normal_(") {
            writeln!(
                w,
                "/* Draws the n values at x in order, with the standard deviation std. */\nFRUGL_KERNEL void fill_normal_(float *x, ptrdiff_t n, frugl_rng *r, double std)\n{{\n    ptrdiff_t i;\n    for (i = 0; i < n; i++)\n        x[i] = (float)(frugl_rng_normal(r) * std);\n}}\n"
            )
            .unwrap();
        }
        self.create_uninit(w);
        writeln!(w, "{n}_model *{n}_create(void *arena, uint64_t seed)\n{{").unwrap();
        writeln!(w, "    uint8_t *A_ = (uint8_t *)arena;").unwrap();
        if body.contains("for (i") {
            writeln!(w, "    ptrdiff_t i;").unwrap();
        }
        if rng {
            writeln!(w, "    frugl_rng rng = frugl_rng_seed(seed);").unwrap();
        } else {
            writeln!(w, "    (void)seed;").unwrap();
        }
        writeln!(w, "    memset(A_, 0, {HEADER_BYTES});").unwrap();
        w.push_str(&body);
        writeln!(w, "    return ({n}_model *)arena;\n}}\n").unwrap();
    }

    fn external_decl(&self, w: &mut String) {
        writeln!(
            w,
            "/* Runs kernels first to end - 1, which are defined elsewhere. */\nvoid {}_external(uint8_t *A_, int first, int end);\n",
            self.name
        )
        .unwrap();
    }

    /// The table of what comes from the disk into memory and what leaves it
    /// before which kernel, and the function that does it. Gives these kernels,
    /// or none if no params lie on the disk.
    fn disk_table(&self, w: &mut String) -> Vec<usize> {
        let parts = parts_on_disk(self.p);
        if parts.is_empty() {
            return Vec::new();
        }
        let moves = moves(&parts);
        let mut rows = String::new();
        for m in &moves {
            let x = &parts[m.part];
            for r in bytes_on_disk(self.p, x).iter().filter(|r| !r.is_empty()) {
                let at = self.addr(x.buf);
                let (from, end) = (at + r.start, at + r.end);
                writeln!(rows, "    {{{}, {}, {from}, {end}}},", m.at, m.comes as u8).unwrap();
            }
        }
        let n = self.name;
        writeln!(
            w,
            r#"/* The params on the disk lie in a file that is mapped at the end of the arena.
 * Before kernel `at` the bytes [from, end) come into memory, a little before a
 * kernel reads them, or leave it after the last one that did. */
#if defined(_WIN32)
struct frugl_range {{
    void *at;
    size_t bytes;
}};
__declspec(dllimport) void *__stdcall GetCurrentProcess(void);
__declspec(dllimport) int __stdcall PrefetchVirtualMemory(void *process, size_t n, struct frugl_range *r, unsigned long flags);
__declspec(dllimport) int __stdcall VirtualUnlock(void *at, size_t bytes);
#else
int madvise(void *at, size_t bytes, int advice);
#endif
static const struct {{
    int at, comes;
    ptrdiff_t from, end;
}} disk_[] = {{
{rows}    {{-1, 0, 0, 0}}}};

/* Does what the table says for kernel `at`. Row i of it is the next one. */
static int {n}_fetch(uint8_t *A_, int i, int at)
{{
#if !defined(_WIN32)
    enum {{ WILLNEED = 3, DONTNEED = 4, PAGEOUT = 21 }};
#endif
    for (; disk_[i].at == at; i++) {{
        uintptr_t page = {DISK_ALIGN} - 1, a = (uintptr_t)A_ + disk_[i].from, b = (uintptr_t)A_ + disk_[i].end;
        if (disk_[i].comes) {{
            a &= ~page;
#if defined(_WIN32)
            struct frugl_range r = {{(void *)a, ((b + page) & ~page) - a}};
            PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
#else
            madvise((void *)a, ((b + page) & ~page) - a, WILLNEED);
#endif
            continue;
        }}
        /* The pages at the ends may hold parts of others. */
        a = (a + page) & ~page;
        b &= ~page;
        if (a < b) {{
#if defined(_WIN32)
            /* Nobody locked these pages. To unlock them then takes them out of
             * the memory of this process. */
            VirtualUnlock((void *)a, b - a);
#else
            /* Without PAGEOUT, which only Linux has, the pages stay in the
             * system's cache and push out some that are still to be read. */
            madvise((void *)a, b - a, PAGEOUT);
            madvise((void *)a, b - a, DONTNEED);
#endif
        }}
    }}
    return i;
}}
"#
        )
        .unwrap();
        moves.iter().map(|m| m.at).collect()
    }

    /// `<name>_step_v`, which runs the kernels in order. `calls` has the
    /// function of each kernel and where its offsets start in `at_`. With
    /// `parts`, the kernels are split over several files. With `table`, a
    /// loop runs them from a table, which compiles much faster than
    /// thousands of calls, and no kernel is external.
    fn step_v(&self, w: &mut String, calls: &[(String, usize)], parts: bool, table: bool) {
        let n = self.name;
        if table {
            writeln!(w, "static const struct {{\n    void (*run)(uint8_t *A_, const ptrdiff_t *o_);\n    int at;\n}} step_[] = {{").unwrap();
            for (f, at) in calls {
                writeln!(w, "    {{{f}, {at}}},").unwrap();
            }
            writeln!(w, "}};\n").unwrap();
        }
        if self.external.contains(&true) && !parts {
            self.external_decl(w);
        }
        let read = self.disk_table(w);
        let fetch = |w: &mut String, i: &str| {
            writeln!(w, "        r_ = {n}_fetch(A_, r_, {i});").unwrap();
        };
        if self.watched {
            writeln!(
                w,
                "/* The step calls `watch` with `on` and the number of kernels that have run,\n   before the first kernel and after each one, on the thread that set it. */\nstatic __thread void (*watch_)(void *on, int done);\nstatic __thread void *on_;\n\nvoid {n}_watch(void (*watch)(void *on, int done), void *on)\n{{\n    watch_ = watch;\n    on_ = on;\n}}\n"
            )
            .unwrap();
        }
        writeln!(
            w,
            "float {n}_step_v({n}_model *model, const void *const *inputs, const float *scalars)\n{{"
        )
        .unwrap();
        writeln!(w, "    uint8_t *A_ = (uint8_t *)model;").unwrap();
        if self.p.inputs.is_empty() {
            writeln!(w, "    (void)inputs;").unwrap();
        }
        if self.p.scalars.is_empty() {
            writeln!(w, "    (void)scalars;").unwrap();
        }
        writeln!(w, "    *(int *)A_ = FRUGL_OK;").unwrap();
        if !read.is_empty() {
            writeln!(w, "    int r_ = 0;").unwrap();
        }
        let crossings = self.p.crossings();
        let mut next = crossings.iter().peekable();
        if !crossings.is_empty() {
            writeln!(w, "{}", cross_decl(self.p)).unwrap();
        }
        for (i, &b) in self.p.inputs.iter().enumerate() {
            if crossings.iter().any(|c| c.buf == b) {
                continue;
            }
            let bytes = self.p.buffer(b).bytes();
            writeln!(
                w,
                "    memcpy(A_ + {}, inputs[{i}], {bytes});",
                self.addr(b)
            )
            .unwrap();
        }
        for (i, &b) in self.p.scalars.iter().enumerate() {
            writeln!(
                w,
                "    memcpy(A_ + {}, &scalars[{i}], sizeof(float));",
                self.addr(b)
            )
            .unwrap();
        }
        if self.watched {
            writeln!(w, "    watch_(on_, 0);").unwrap();
        }
        let mut cross = |w: &mut String, at: usize| {
            while let Some(c) = next.next_if(|c| c.at <= at) {
                let (id, takes, bytes) = (c.id, c.takes as u8, self.p.buffer(c.buf).bytes());
                writeln!(
                    w,
                    "    if (cross_->pass(cross_->with, {id}, {takes}, A_ + {}, {bytes})) {{\n        *(int *)A_ = FRUGL_ERR_CROSS;\n        return NAN;\n    }}",
                    self.addr(c.buf)
                )
                .unwrap();
            }
        };
        let mut i = 0;
        if table {
            // This stops where the calls below do, or before.
            i = calls.len();
            writeln!(w, "    for (int i = 0; i < {i}; i++) {{").unwrap();
            if !read.is_empty() {
                fetch(w, "i");
            }
            writeln!(w, "        step_[i].run(A_, at_ + step_[i].at);\n        if (*(int *)A_ != FRUGL_OK)\n            return NAN;\n    }}").unwrap();
        }
        while i < self.p.kernels.len() {
            cross(w, i);
            if self.external[i] {
                let end = (i..self.p.kernels.len())
                    .find(|&j| !self.external[j])
                    .unwrap_or(self.p.kernels.len());
                writeln!(w, "    {n}_external(A_, {i}, {end});").unwrap();
                i = end;
                continue;
            }
            if read.contains(&i) {
                fetch(w, &i.to_string());
            }
            let (f, at) = &calls[i];
            match f.ends_with(&format!("k{i}")) {
                true => writeln!(w, "    {f}(A_, at_ + {at});"),
                false => writeln!(w, "    {f}(A_, at_ + {at}); /* k{i} */"),
            }
            .unwrap();
            // Stop before any later kernel writes params or state.
            if matches!(&self.p.kernels[i].body, KernelBody::Loop(l) if indexed(l)) {
                writeln!(w, "    if (*(int *)A_ != FRUGL_OK)\n        return NAN;").unwrap();
            }
            if self.watched {
                writeln!(w, "    watch_(on_, {});", i + 1).unwrap();
            }
            i += 1;
        }
        cross(w, i);
        if read.contains(&i) {
            fetch(w, &i.to_string());
        }
        writeln!(w, "    if (*(int *)A_ != FRUGL_OK)\n        return NAN;").unwrap();
        match self.loss() {
            Some(b) => writeln!(w, "    return *(const float *)(A_ + {});", self.addr(b)),
            None => writeln!(w, "    return 0.0f;"),
        }
        .unwrap();
        writeln!(w, "}}\n").unwrap();
    }

    /// `<name>_step`, which passes its typed arguments to `<name>_step_v`.
    fn step_typed(&self, w: &mut String) {
        let n = self.name;
        let up = n.to_ascii_uppercase();
        let names = self.arg_names();
        writeln!(w, "{}\n{{", self.step_signature()).unwrap();
        let ni = self.p.inputs.len();
        let list = |xs: &[String], zero: &str| {
            let mut v = xs.to_vec();
            v.push(zero.into());
            v.join(", ")
        };
        writeln!(
            w,
            "    const void *in_[{up}_NUM_INPUTS + 1] = {{{}}};",
            list(&names[..ni], "0")
        )
        .unwrap();
        writeln!(
            w,
            "    float sc_[{up}_NUM_SCALARS + 1] = {{{}}};",
            list(&names[ni..], "0.0f")
        )
        .unwrap();
        writeln!(w, "    return {n}_step_v(model, in_, sc_);\n}}\n").unwrap();
    }

    fn accessors(&self, w: &mut String) {
        let n = self.name;
        let up = n.to_ascii_uppercase();
        writeln!(
            w,
            "int {n}_error(const {n}_model *model)\n{{\n    return *(const int *)model;\n}}\n"
        )
        .unwrap();
        writeln!(
            w,
            "const void *{n}_output(const {n}_model *model, int i)\n{{\n    if (i < 0 || i >= {up}_NUM_OUTPUTS)\n        return NULL;\n    return (const uint8_t *)model + output_offset[i];\n}}\n"
        )
        .unwrap();
        writeln!(
            w,
            "void *{n}_persistent_data({n}_model *model, int i)\n{{\n    if (i < 0 || i >= {up}_NUM_PERSISTENT)\n        return NULL;\n    return (uint8_t *)model + persistent_offset[i];\n}}\n"
        )
        .unwrap();
    }

    /// `<name>_save` and `<name>_load`.
    fn files(&self, w: &mut String) {
        let n = self.name;
        let up = n.to_ascii_uppercase();
        writeln!(
            w,
            "int {n}_save(const {n}_model *model, const char *path)\n{{\n    const uint8_t *data[{up}_NUM_PERSISTENT + 1];\n    int i;\n    for (i = 0; i < {up}_NUM_PERSISTENT; i++)\n        data[i] = (const uint8_t *)model + persistent_offset[i];\n    return frugl_save(path, {n}_persistent, {up}_NUM_PERSISTENT, data);\n}}\n"
        )
        .unwrap();
        writeln!(
            w,
            "int {n}_load({n}_model *model, const char *path)\n{{\n    uint8_t *data[{up}_NUM_PERSISTENT + 1];\n    int i;\n    for (i = 0; i < {up}_NUM_PERSISTENT; i++)\n        data[i] = (uint8_t *)model + persistent_offset[i];\n    return frugl_load(path, {n}_persistent, {up}_NUM_PERSISTENT, data);\n}}\n"
        )
        .unwrap();
    }
}

/// The variable through which a step passes values to another card.
pub fn cross_decl(p: &KernelProgram) -> String {
    format!(
        "    const frugl_cross *cross_ = (const frugl_cross *)inputs[{}];",
        p.inputs.len()
    )
}

/// Splits kernels `0..count` into ranges whose functions have about the
/// same bytes of C, given the kernel that names each function and the bytes
/// of its C, in order. Each range has at least `split` bytes. Without
/// `split`, or with fewer than twice its bytes, all kernels are one range.
fn parts(functions: &[(usize, usize)], count: usize, split: Option<usize>) -> Vec<Range<usize>> {
    let total: usize = functions.iter().map(|f| f.1).sum();
    let n = split.map_or(1, |b| (total / b.max(1)).max(1));
    let mut starts = vec![0];
    let mut sum = 0;
    for &(i, bytes) in functions {
        if starts.len() < n && sum >= total * starts.len() / n {
            starts.push(i);
        }
        sum += bytes;
    }
    starts.push(count);
    starts.windows(2).map(|s| s[0]..s[1]).collect()
}

/// True if loop nest `l` loads or stores at a runtime index, which it
/// checks and reports in the step status.
pub fn indexed(l: &LoopNest) -> bool {
    l.passes.iter().any(|p| {
        p.insts
            .iter()
            .any(|(_, i)| matches!(i, Inst::Load(a) if a.index.is_some()))
            || p.stores.iter().any(|st| st.access.index.is_some())
    })
}

/// Whether the C of `pass` stops at its limit: it has one inner loop and
/// stores only f32 values at places that no runtime index picks, so the
/// zeros past the limit can be stored without computing them.
fn stops_at_limit(p: &KernelProgram, pass: &Pass) -> bool {
    let plain = |s: &Store| {
        !s.accumulate && s.access.index.is_none() && p.buffer(s.access.buf).dtype == DType::F32
    };
    pass.inner.len() == 1 && pass.stores.iter().all(plain)
}

/// The kind of a B in `d` for `frugl_sgemm_picked` of `frugl_rt.h`. Those of the
/// quantized ones less 2 are the first argument of `frugl_sgemm_q`.
fn kind_of(d: DType) -> usize {
    match d {
        DType::BF16 => 1,
        DType::Q8 => 2,
        DType::Q4 => 3,
        DType::Ternary => 4,
        _ => 0,
    }
}

/// Whether `g` with an f32 B has so few rows of C that a CBLAS library is
/// slower than dot products: `frugl_sgemm_few` of `frugl_rt.h` computes it.
fn few_rows(g: &Gemm) -> bool {
    g.m <= FEW_ROWS && !g.ta && g.tb
}

/// The C statement that adds `value` to the accumulator of `red`.
fn reduce(red: &Reduction, value: &str) -> String {
    let a = red.acc.0;
    match red.op {
        ReduceOp::Sum if red.wide => format!("w{a} = w{a} + (double){value};"),
        ReduceOp::Sum => format!("r{a} = r{a} + {value};"),
        ReduceOp::Max => format!("r{a} = frugl_topf(r{a}, {value});"),
    }
}

/// Whether `pass` computes the values of a sum, so that the loop of the
/// values is worth a loop of its own. A value that is only loaded is not.
fn chunked(l: &LoopNest, pass: &Pass) -> bool {
    let computed = |r: &Reduction| {
        let made = pass.insts.iter().find(|(reg, _)| *reg == r.value);
        r.op == ReduceOp::Sum && !matches!(made, Some((_, Inst::Load(_))) | None)
    };
    let float = |r: &Reduction| l.regs[r.value.index()] == DType::F32;
    !pass.inner.is_empty()
        && pass.reductions.iter().any(computed)
        && pass.reductions.iter().all(float)
}

/// How many outputs next to each other a nest that sums computes at the same
/// time, if it does. Each sum has to add its values in order, so a processor
/// waits for every addition of one sum but not between those of several. The
/// loop over the outputs then is the innermost one.
///
/// If the values of these outputs lie next to each other, it uses SIMD and is
/// long, to read much of a plane before the next one. Planes often lie a
/// multiple of 4096 bytes apart, so otherwise it reads 8 at a time, as many as
/// fit in the L1 cache. That only pays for long sums: a processor already
/// overlaps the end of a short sum with the start of the next one.
///
/// All loads of such a group come before its stores. They read what they
/// would one output at a time, because no output reads another one's.
fn abreast(l: &LoopNest) -> Option<usize> {
    let (pass, rest) = l.passes.split_first()?;
    let sum =
        |r: &Reduction| r.op == ReduceOp::Sum && !r.wide && l.regs[r.value.index()] == DType::F32;
    // This path writes the C library's functions, which differ in the last bit
    // from frugl's own, so a loop with them must not come here. They would take
    // most of its time anyway. The number of a loop would change where loops
    // are joined.
    let other = |i: &Inst| {
        use UnaryOp::*;
        matches!(
            i,
            Inst::Unary(Exp | Log | Tanh | Sin | Cos, _)
                | Inst::Binary(BinaryOp::Pow, ..)
                | Inst::Index(_)
        )
    };
    let fits = !l.outer.is_empty()
        && l.ordered == 0
        && !indexed(l)
        && !pass.inner.is_empty()
        && !pass.reductions.is_empty()
        && pass.reductions.iter().all(sum)
        && pass.stores.is_empty()
        && !l
            .passes
            .iter()
            .flat_map(|p| &p.insts)
            .any(|(_, i)| other(i))
        && rest
            .iter()
            .all(|p| p.inner.is_empty() && p.reductions.is_empty());
    if !fits {
        return None;
    }
    let outer = joined_outer(l);
    let (last, &size) = outer.iter().enumerate().next_back()?;
    let near = pass.insts.iter().all(|(_, i)| match i {
        Inst::Load(a) => (0..=1).contains(&a.strides[l.outer.len() - 1]),
        _ => true,
    });
    if !near && pass.inner.iter().product::<usize>() < 512 {
        return None;
    }
    // The first loop is the one that the threads split.
    let sizes: &[usize] = match (near, last) {
        (true, 0) => &[16],
        (true, _) => &[512, 256, 128, 64, 32, 16],
        (false, _) => &[8],
    };
    sizes.iter().copied().find(|n| size > 0 && size % n == 0)
}

/// How many of the last outer loops of `l` after the first one run as one loop,
/// as every access steps through them without a gap.
fn joinable(l: &LoopNest) -> usize {
    let mut n = 1;
    while l.outer.len() > n + 1 {
        let k = l.outer.len() - 1 - n;
        let size = l.outer[k + 1] as isize;
        let mut accesses = l.passes.iter().flat_map(|p| p.accesses());
        if !accesses.all(|a| a.strides[k] == a.strides[k + 1] * size) {
            break;
        }
        n += 1;
    }
    n
}

/// The sizes of the outer loops of [`joined`].
fn joined_outer(l: &LoopNest) -> Vec<usize> {
    let (n, mut outer) = (joinable(l), l.outer.clone());
    let end = outer.len().saturating_sub(n);
    let size = outer.drain(end..).product();
    outer.push(size);
    outer
}

/// `l` with its [`joinable`] loops as one.
fn joined(l: &LoopNest) -> LoopNest {
    let (n, mut l) = (joinable(l), l.clone());
    l.outer = joined_outer(&l);
    let at = l.outer.len() - 1;
    for a in l.passes.iter_mut().flat_map(|p| p.accesses_mut()) {
        a.strides.drain(at..at + n - 1);
    }
    l
}

/// The iterations of the last loop but one that a pass of [`adds_rows`] runs
/// together.
const ROWS: usize = 4;

/// Whether every iteration of the last loop but one of `pass` adds to the same
/// row of a buffer, as the scan of a linear attention does for each row of its
/// state. [`ROWS`] iterations then run together, so that the row is read and
/// written once for them. An element adds its values in the same order.
///
/// Anything else that the pass stores has to go to other elements in each of
/// these iterations, which read it at the same place at most.
fn adds_rows(p: &KernelProgram, pass: &Pass) -> bool {
    let &[.., rows, cols] = &pass.inner[..] else {
        return false;
    };
    let stored = |a: &Access| pass.stores.iter().find(|s| s.access.buf == a.buf);
    let f32 = |a: &Access| p.buffer(a.buf).dtype == DType::F32;
    let store = |s: &Store| {
        let a = &s.access;
        let &[.., down, right] = &a.strides[..] else {
            return false;
        };
        f32(a)
            && right == 1
            && match s.accumulate {
                true => down == 0,
                false => down.unsigned_abs() >= cols,
            }
            // No other store of the pass goes to the buffer.
            && pass.stores.iter().filter(|o| o.access.buf == a.buf).count() == 1
    };
    rows.is_multiple_of(ROWS)
        && pass.limit.is_none()
        && pass.reductions.is_empty()
        && pass.accesses().all(|a| a.index.is_none())
        && pass.stores.iter().any(|s| s.accumulate)
        && pass.stores.iter().all(store)
        && pass.insts.iter().all(|(_, i)| match i {
            Inst::Load(a) => stored(a).is_none_or(|s| !s.accumulate && s.access == *a),
            _ => true,
        })
}

/// Whether `pass` only takes maximums over its loops, of values that the last
/// loop reads in order. Values that are a row apart gain nothing from it.
fn lanes(l: &LoopNest, pass: &Pass) -> bool {
    let apart = |a: &Access| a.strides.last().is_some_and(|s| s.abs() > 1);
    if pass.accesses().any(apart) {
        return false;
    }
    let max = |r: &Reduction| r.op == ReduceOp::Max && l.regs[r.value.index()] == DType::F32;
    !pass.inner.is_empty() && !pass.reductions.is_empty() && pass.reductions.iter().all(max)
}

fn uses_of_access(a: &Access, uses: &mut [usize]) {
    if let Some(i) = &a.index {
        uses[i.reg.index()] += 1;
    }
}
