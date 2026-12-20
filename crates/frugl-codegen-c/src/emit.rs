//! Emission of the model header and source.

use crate::c_ident;
use crate::expr::{element, inst, literal, reg_ty, storage_ty, store};
use frugl_ir::{DType, Init, Origin, QBLOCK, ReduceOp};
use frugl_sched::{
    ALIGN, Access, Arena, BufKind, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout,
    LoopNest,
};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use std::ops::Range;

/// Bytes before the persistent arena. The first `int` is the step status.
const HEADER_BYTES: u64 = 64;

/// Outer loops with fewer element iterations than this stay serial.
const PARALLEL_MIN_WORK: usize = 1 << 15;

/// GEMMs with fewer multiply-adds than this stay serial.
const PARALLEL_MIN_FLOPS: usize = 1 << 20;

/// The same for a GEMM with a bf16, q8 or q4 B. Its few rows of C, as for
/// the next token of a sampler, are dot products that wait on memory, so
/// smaller ones gain from threads.
const PARALLEL_MIN_BF16: usize = 1 << 16;

pub struct Model<'a> {
    p: &'a KernelProgram,
    layout: &'a Layout,
    name: &'a str,
    /// Kernels left out and run by `<name>_external`.
    external: &'a [bool],
    persistent_base: u64,
    transient_base: u64,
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

const C_KEYWORDS: &[&str] = &[
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else",
    "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long", "register",
    "restrict", "return", "short", "signed", "sizeof", "static", "struct", "switch", "typedef",
    "union", "unsigned", "void", "volatile", "while", "model",
];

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
            persistent_base,
            transient_base,
        }
    }

    pub fn arena_bytes(&self) -> u64 {
        self.transient_base + self.layout.transient_bytes
    }

    /// Byte offset of a buffer from the start of the arena.
    pub fn addr(&self, b: BufferId) -> u64 {
        match self.layout.of(b) {
            (Arena::Persistent, off) => self.persistent_base + off,
            (Arena::Transient, off) => self.transient_base + off,
        }
    }

    /// Parameter names of the typed step function, one per input then one
    /// per scalar.
    fn arg_names(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        self.p
            .inputs
            .iter()
            .chain(&self.p.scalars)
            .map(|&b| {
                let mut n = c_ident(&self.p.buffer(b).name);
                while C_KEYWORDS.contains(&n.as_str())
                    || n.ends_with('_')
                    || !seen.insert(n.clone())
                {
                    n.push('_');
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

    /// `<name>.c` and, if `split` splits the kernels into parts, the files
    /// of the parts after the first: `<name>_1.c`, `<name>_2.c` and so on,
    /// with `<name>_parts.h`, which declares what the files share. The step
    /// runs part `p` by calling `<name>_run<p>`.
    pub fn sources(&self, split: Option<usize>) -> Vec<(String, String)> {
        let n = self.name;
        let up = n.to_ascii_uppercase();
        let kernels: Vec<(usize, String)> = (0..self.p.kernels.len())
            .filter(|&i| !self.external[i])
            .map(|i| {
                let mut c = String::new();
                self.kernel(&mut c, i, &self.p.kernels[i]);
                (i, c)
            })
            .collect();
        let parts = parts(&kernels, self.p.kernels.len(), split);
        let pool = kernels.iter().any(|&(i, _)| {
            let k = &self.p.kernels[i];
            parallel_rows(k).is_some()
                || matches!(&k.body, KernelBody::Gemm(g) if parallel_tiles(g))
        });
        let in_part = |r: Range<usize>| kernels.iter().filter(move |(i, _)| r.contains(i));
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
        match parts.len() {
            1 => writeln!(w, "#include \"{n}.h\"\n"),
            _ => writeln!(w, "#include \"{n}_parts.h\"\n"),
        }
        .unwrap();
        self.buffer_map(w);
        self.init_tables(w);
        if pool {
            writeln!(w, "FRUGL_POOL({n}_pool)\n").unwrap();
        }
        for (_, c) in in_part(parts[0].clone()) {
            w.push_str(c);
        }
        self.tables(w);
        writeln!(
            w,
            "size_t {n}_arena_bytes(void)\n{{\n    return {up}_ARENA_BYTES;\n}}\n"
        )
        .unwrap();
        self.create(w);
        self.step_v(w, &parts);
        self.step_typed(w);
        self.accessors(w);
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
        if pool {
            writeln!(w, "extern FRUGL_HIDDEN frugl_pool {n}_pool;\n").unwrap();
        }
        if self.external.contains(&true) {
            self.external_decl(w);
        }
        for (p, r) in parts.iter().enumerate().skip(1) {
            writeln!(
                w,
                "/* Runs kernels {} to {} in {n}_{p}.c. */\nFRUGL_HIDDEN void {n}_run{p}(uint8_t *A_);\n",
                r.start,
                r.end - 1
            )
            .unwrap();
        }
        writeln!(w, "#endif").unwrap();
        files.insert(0, (format!("{n}_parts.h"), h));
        for (p, r) in parts.iter().enumerate().skip(1) {
            let mut s = String::new();
            let w = &mut s;
            writeln!(w, "/* {n}_{p}.c: generated by frugl. Do not edit. */\n").unwrap();
            writeln!(w, "#include \"{n}_parts.h\"\n").unwrap();
            for (_, c) in in_part(r.clone()) {
                w.push_str(c);
            }
            writeln!(w, "FRUGL_HIDDEN void {n}_run{p}(uint8_t *A_)\n{{").unwrap();
            self.run(w, r.clone(), "return;");
            writeln!(w, "}}").unwrap();
            files.push((format!("{n}_{p}.c"), s));
        }
        files
    }

    /// The parts of the source that neither run kernels nor read the arena
    /// after `create`: the buffer map, the tables, `<name>_arena_bytes`,
    /// `<name>_create`, `<name>_create_uninit` and the typed `<name>_step`.
    pub fn host_source(&self) -> String {
        let n = self.name;
        let up = n.to_ascii_uppercase();
        let mut s = String::new();
        let w = &mut s;
        self.buffer_map(w);
        self.init_tables(w);
        self.tables(w);
        writeln!(
            w,
            "size_t {n}_arena_bytes(void)\n{{\n    return {up}_ARENA_BYTES;\n}}\n"
        )
        .unwrap();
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

    fn kernel(&self, w: &mut String, i: usize, k: &Kernel) {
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
        let body = |w: &mut String, rows: bool| match &k.body {
            KernelBody::Loop(l) => self.loop_nest(w, l, rows),
            KernelBody::Gemm(g) => self.gemm(w, g, rows),
            KernelBody::Attention(_) => {
                unreachable!("only CUDA is scheduled with attention kernels")
            }
        };
        match parallel_rows(k) {
            Some(rows) => {
                writeln!(
                    w,
                    "FRUGL_KERNEL void k{i}_rows(uint8_t *A_, ptrdiff_t lo, ptrdiff_t hi, int *status)\n{{"
                )
                .unwrap();
                body(w, true);
                writeln!(w, "}}\n").unwrap();
                writeln!(
                    w,
                    "FRUGL_KERNEL void k{i}(uint8_t *A_)\n{{\n    frugl_parallel(&{}_pool, k{i}_rows, A_, {rows});\n}}\n",
                    self.name
                )
                .unwrap();
            }
            None => {
                writeln!(w, "FRUGL_KERNEL void k{i}(uint8_t *A_)\n{{").unwrap();
                body(w, false);
                writeln!(w, "}}\n").unwrap();
            }
        }
    }

    /// The body of a GEMM kernel. With `rows`, the body of its rows
    /// function, which runs batches `lo` to `hi`. A single large GEMM
    /// splits its tiles over the thread pool instead.
    fn gemm(&self, w: &mut String, g: &Gemm, rows: bool) {
        let ptr = |w: &mut String, name: &str, c: bool, m: &frugl_sched::Matrix| {
            let q = if c { "const " } else { "" };
            let ty = storage_ty(m.dtype);
            let off = match m.offset {
                0 => String::new(),
                o => format!(" + {o}"),
            };
            writeln!(
                w,
                "    {q}{ty} *{name} = ({q}{ty} *)(A_ + {}){off};",
                self.addr(m.buf)
            )
            .unwrap();
        };
        ptr(w, "a", true, &g.a);
        let q = g.b.dtype;
        if q.is_quantized() {
            // The codes of B's first element and the scale of its block.
            let (at, buf) = (self.addr(g.b.buf), self.p.buffer(g.b.buf));
            writeln!(
                w,
                "    const uint8_t *b = (const uint8_t *)(A_ + {at}) + {};",
                q.code_bytes(g.b.offset)
            )
            .unwrap();
            writeln!(
                w,
                "    const uint16_t *s = (const uint16_t *)(A_ + {}) + {};",
                at + q.code_bytes(buf.elems),
                g.b.offset / QBLOCK
            )
            .unwrap();
        } else {
            ptr(w, "b", true, &g.b);
        }
        ptr(w, "c", false, &g.c);
        // A dimension with a limit runs only as far as the cache is filled.
        let mut dim = |name: &str, n: usize, l: &Option<frugl_sched::Limit>| match l {
            Some(l) => {
                let at = self.addr(l.buf) + 4 * l.offset as u64;
                writeln!(
                    w,
                    "    int {name} = frugl_limit(*(const int32_t *)(A_ + {at}), {n});"
                )
                .unwrap();
                name.to_string()
            }
            None => n.to_string(),
        };
        let (n, k) = (dim("n_", g.n, &g.n_limit), dim("k_", g.k, &g.k_limit));
        // A bf16, q8 or q4 B has a GEMM of its own.
        let split = parallel_tiles(g);
        let pool = format!("&{}_pool, ", self.name);
        let callee = match q {
            DType::BF16 if split => format!("frugl_sgemm_bf16_split({pool}"),
            DType::BF16 => "frugl_sgemm_bf16(".into(),
            DType::Q8 if split => format!("frugl_sgemm_q_split({pool}0, "),
            DType::Q8 => "frugl_sgemm_q(0, ".into(),
            DType::Q4 if split => format!("frugl_sgemm_q_split({pool}1, "),
            DType::Q4 => "frugl_sgemm_q(1, ".into(),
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
            let at = |stride: u64| step(p, stride);
            let stride = |m: &frugl_sched::Matrix| at(m.batch_stride as u64);
            // B of a batch is its own matrix, or the one `x` picks.
            let bat = |stride: u64| step(if g.pick.is_some() { "x" } else { p }, stride);
            let b = match q.is_quantized() {
                true => format!(
                    "b{}, s{}",
                    bat(q.code_bytes(g.b.batch_stride)),
                    bat((g.b.batch_stride / QBLOCK) as u64)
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
            let at = self.addr(i.buf) + 4 * i.offset as u64;
            let (lo, hi) = match rows {
                true => ("lo".to_string(), "hi".to_string()),
                false => {
                    writeln!(w, "    int *status = (int *)A_;").unwrap();
                    ("0".to_string(), g.batch.to_string())
                }
            };
            writeln!(w, "    const int32_t *ix = (const int32_t *)(A_ + {at});").unwrap();
            writeln!(w, "    ptrdiff_t p;").unwrap();
            writeln!(w, "    for (p = {lo}; p < {hi}; p++) {{").unwrap();
            writeln!(
                w,
                "        ptrdiff_t x = frugl_index(status, ix[p * {}], {});",
                i.stride, i.bound
            )
            .unwrap();
            writeln!(w, "        {}\n    }}", call("p")).unwrap();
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

    /// The body of a loop kernel. With `rows`, the body of its rows
    /// function: the first outer loop runs from `lo` to `hi` and index
    /// errors go to the `status` argument.
    fn loop_nest(&self, w: &mut String, l: &LoopNest, rows: bool) {
        // One pointer per buffer, writable if any store targets it.
        let mut bufs: BTreeMap<BufferId, bool> = BTreeMap::new();
        for pass in &l.passes {
            for (_, inst) in &pass.insts {
                if let Inst::Load(a) = inst {
                    bufs.entry(a.buf).or_insert(false);
                }
            }
            for st in &pass.stores {
                bufs.insert(st.access.buf, true);
            }
        }
        // A kernel may write a buffer over the memory of one it reads, so
        // those pointers may alias.
        let range = |b: BufferId| (self.addr(b), self.addr(b) + self.p.buffer(b).bytes());
        let shares = |b: BufferId| {
            let (lo, hi) = range(b);
            bufs.keys().any(|&o| {
                let (olo, ohi) = range(o);
                o != b && lo < ohi && olo < hi
            })
        };
        for (&b, &written) in &bufs {
            let ty = storage_ty(self.p.buffer(b).dtype);
            let q = if written { "" } else { "const " };
            let r = if shares(b) { "" } else { "restrict " };
            writeln!(
                w,
                "    {q}{ty} *{r}{b} = ({q}{ty} *)(A_ + {});",
                self.addr(b)
            )
            .unwrap();
        }
        match (rows, indexed(l)) {
            (false, true) => writeln!(w, "    int *status = (int *)A_;").unwrap(),
            (true, false) => writeln!(w, "    (void)status;").unwrap(),
            _ => {}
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
        for (k, &d) in l.outer.iter().enumerate() {
            let (lo, hi) = if rows && k == 0 {
                ("lo".to_string(), "hi".to_string())
            } else {
                ("0".to_string(), d.to_string())
            };
            writeln!(
                w,
                "{}for (ptrdiff_t i{k} = {lo}; i{k} < {hi}; i{k}++) {{",
                ind(depth)
            )
            .unwrap();
            depth += 1;
        }
        let mut ix = 0;
        for pass in &l.passes {
            let base = depth;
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
            for (j, &n) in pass.inner.iter().enumerate() {
                let k = l.outer.len() + j;
                writeln!(
                    w,
                    "{}for (ptrdiff_t i{k} = 0; i{k} < {n}; i{k}++) {{",
                    ind(d)
                )
                .unwrap();
                d += 1;
            }
            let pad = ind(d);
            for (r, i) in &pass.insts {
                let rhs = inst(self.p, &l.regs, *r, i, |a| {
                    self.access(w, &pad, a, nl, &mut ix)
                });
                writeln!(w, "{pad}{} r{} = {rhs};", reg_ty(l.regs[r.index()]), r.0).unwrap();
                if uses[r.index()] == 0 {
                    writeln!(w, "{pad}(void)r{};", r.0).unwrap();
                }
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
                let at = self.access(w, &pad, &st.access, nl, &mut ix);
                let v = store(self.p.buffer(st.access.buf).dtype, st.value);
                if st.accumulate {
                    writeln!(w, "{pad}{at} = {at} + {v};").unwrap();
                } else {
                    writeln!(w, "{pad}{at} = {v};").unwrap();
                }
            }
            while d > base {
                d -= 1;
                writeln!(w, "{}}}", ind(d)).unwrap();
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
    }

    /// The C lvalue of an access. A runtime index is first checked into a
    /// local `xN` on its own line.
    fn access(
        &self,
        w: &mut String,
        pad: &str,
        a: &Access,
        nloops: usize,
        ix: &mut usize,
    ) -> String {
        assert_eq!(a.strides.len(), nloops, "access strides match the loops");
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
        w.push('\n');
    }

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
                    Init::Ones => "1.0f".to_string(),
                    Init::Values(_) => format!("init_{}[i + j_]", b.0),
                    Init::Normal { std } => {
                        rng = true;
                        format!("(float)(frugl_rng_normal(&rng) * {std:?})")
                    }
                };
                writeln!(body, "    /* {} */", comment_safe(&buf.name)).unwrap();
                writeln!(
                    body,
                    "    for (i = 0; i < {}; i += FRUGL_QBLOCK) {{
        float x_[FRUGL_QBLOCK];
        int j_;
        for (j_ = 0; j_ < FRUGL_QBLOCK; j_++)
            x_[j_] = {x};
        frugl_q_store({}, x_, A_ + {at}, {}, i);
    }}",
                    buf.elems,
                    (buf.dtype == DType::Q4) as u8,
                    buf.dtype.code_bytes(buf.elems)
                )
                .unwrap();
                continue;
            }
            let text = match init {
                Init::Zeros => fill(&literal(0.0, buf.dtype)),
                Init::Ones => fill(&literal(1.0, buf.dtype)),
                Init::Values(_) => {
                    format!("    memcpy(A_ + {at}, init_{}, {});\n", b.0, buf.bytes())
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
        writeln!(
            w,
            "{n}_model *{n}_create_uninit(void *arena)\n{{\n    *(int *)arena = 0;\n    return ({n}_model *)arena;\n}}\n"
        )
        .unwrap();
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

    /// `<name>_step_v`, which runs the kernels of `parts[0]` itself and
    /// those of each later part `p` by calling `<name>_run<p>`.
    fn step_v(&self, w: &mut String, parts: &[Range<usize>]) {
        let n = self.name;
        if self.external.contains(&true) && parts.len() == 1 {
            self.external_decl(w);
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
        for (i, &b) in self.p.inputs.iter().enumerate() {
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
        self.run(w, parts[0].clone(), "return NAN;");
        for p in 1..parts.len() {
            writeln!(w, "    {n}_run{p}(A_);").unwrap();
            // The last part is followed by the check below.
            if p + 1 < parts.len() {
                writeln!(w, "    if (*(int *)A_ != FRUGL_OK)\n        return NAN;").unwrap();
            }
        }
        writeln!(w, "    if (*(int *)A_ != FRUGL_OK)\n        return NAN;").unwrap();
        match self.loss() {
            Some(b) => writeln!(w, "    return *(const float *)(A_ + {});", self.addr(b)),
            None => writeln!(w, "    return 0.0f;"),
        }
        .unwrap();
        writeln!(w, "}}\n").unwrap();
    }

    /// Calls kernels `range` in order. After a kernel that reports index
    /// errors, it runs `fail` if the kernel did.
    fn run(&self, w: &mut String, range: Range<usize>, fail: &str) {
        let n = self.name;
        let mut i = range.start;
        while i < range.end {
            if self.external[i] {
                let end = (i..range.end)
                    .find(|&j| !self.external[j])
                    .unwrap_or(range.end);
                writeln!(w, "    {n}_external(A_, {i}, {end});").unwrap();
                i = end;
            } else {
                writeln!(w, "    k{i}(A_);").unwrap();
                // Stop before any later kernel writes params or state.
                if matches!(&self.p.kernels[i].body, KernelBody::Loop(l) if indexed(l)) {
                    writeln!(w, "    if (*(int *)A_ != FRUGL_OK)\n        {fail}").unwrap();
                }
                i += 1;
            }
        }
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

/// Splits kernels `0..count` into ranges with about the same bytes of C,
/// given the C of the kernels that the step runs itself, in order. Each
/// range has at least `split` bytes. Without `split`, or with fewer than
/// twice its bytes, all kernels are one range.
fn parts(kernels: &[(usize, String)], count: usize, split: Option<usize>) -> Vec<Range<usize>> {
    let total: usize = kernels.iter().map(|(_, c)| c.len()).sum();
    let n = split.map_or(1, |b| (total / b.max(1)).max(1));
    let mut starts = vec![0];
    let mut sum = 0;
    for (i, c) in kernels {
        if starts.len() < n && sum >= total * starts.len() / n {
            starts.push(*i);
        }
        sum += c.len();
    }
    starts.push(count);
    starts.windows(2).map(|s| s[0]..s[1]).collect()
}

/// The number of rows of `k` to split over the thread pool, if it has enough
/// work: the first outer iterations of a loop kernel whose outer iterations
/// are independent, or the batches of a GEMM.
/// True if loop nest `l` loads or stores at a runtime index, which it
/// checks and reports in the step status.
fn indexed(l: &LoopNest) -> bool {
    l.passes.iter().any(|p| {
        p.insts
            .iter()
            .any(|(_, i)| matches!(i, Inst::Load(a) if a.index.is_some()))
            || p.stores.iter().any(|st| st.access.index.is_some())
    })
}

fn parallel_rows(k: &Kernel) -> Option<usize> {
    match &k.body {
        KernelBody::Loop(l) => {
            let rows = *l.outer.first()?;
            let work = l.outer.iter().product::<usize>()
                * l.passes
                    .iter()
                    .map(|p| p.inner.iter().product::<usize>())
                    .sum::<usize>();
            (l.parallel && rows > 1 && work >= PARALLEL_MIN_WORK).then_some(rows)
        }
        KernelBody::Gemm(g) => {
            let work = g.batch * g.m * g.n * g.k;
            (g.batch > 1 && work >= PARALLEL_MIN_FLOPS).then_some(g.batch)
        }
        KernelBody::Attention(_) => None,
    }
}

/// Whether `g` is a single GEMM, not a batch of them, with enough work to
/// split its tiles over the thread pool.
fn parallel_tiles(g: &Gemm) -> bool {
    let min = match g.b.dtype {
        DType::BF16 | DType::Q8 | DType::Q4 => PARALLEL_MIN_BF16,
        _ => PARALLEL_MIN_FLOPS,
    };
    g.batch == 1 && g.pick.is_none() && g.m * g.n * g.k >= min
}

fn uses_of_access(a: &Access, uses: &mut [usize]) {
    if let Some(i) = &a.index {
        uses[i.reg.index()] += 1;
    }
}
