//! Emission of the model header and source.

use crate::c_ident;
use frugl_ir::{BinaryOp, DType, Init, Origin, ReduceOp, UnaryOp};
use frugl_sched::{
    ALIGN, Access, Arena, BufKind, BufferId, Gemm, Inst, Kernel, KernelBody, KernelProgram, Layout,
    LoopNest, Reg,
};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;

/// Bytes before the persistent arena. The first `int` is the step status.
const HEADER_BYTES: usize = 64;

/// Outer loops with fewer element iterations than this stay serial.
const PARALLEL_MIN_WORK: usize = 1 << 15;

/// GEMMs with fewer multiply-adds than this stay serial.
const PARALLEL_MIN_FLOPS: usize = 1 << 20;

pub struct Model<'a> {
    p: &'a KernelProgram,
    layout: &'a Layout,
    name: &'a str,
    persistent_base: usize,
    transient_base: usize,
}

fn storage_ty(d: DType) -> &'static str {
    match d {
        DType::F32 => "float",
        DType::I32 => "int32_t",
        DType::Bool => "uint8_t",
        DType::BF16 | DType::F16 => "uint16_t",
        DType::I8 => "int8_t",
    }
}

fn reg_ty(d: DType) -> &'static str {
    match d {
        DType::F32 => "float",
        DType::I32 => "int32_t",
        DType::Bool => "int",
        _ => unreachable!("registers are f32, i32 or bool"),
    }
}

fn dtype_enum(d: DType) -> &'static str {
    match d {
        DType::F32 => "FRUGL_F32",
        DType::BF16 => "FRUGL_BF16",
        DType::F16 => "FRUGL_F16",
        DType::I32 => "FRUGL_I32",
        DType::I8 => "FRUGL_I8",
        DType::Bool => "FRUGL_BOOL",
    }
}

/// A C literal of `v` rounded to `d`, matching the interpreter, which first
/// rounds constants to f32.
fn literal(v: f64, d: DType) -> String {
    let f = v as f32;
    match d {
        DType::F32 if f.is_nan() => "NAN".into(),
        DType::F32 if f.is_infinite() => if f > 0.0 { "INFINITY" } else { "-INFINITY" }.into(),
        DType::F32 => format!("{f:?}f"),
        DType::I32 => match f as i32 {
            i32::MIN => "INT32_MIN".into(),
            i => i.to_string(),
        },
        DType::I8 => (f as i8).to_string(),
        DType::Bool => if f != 0.0 { "1" } else { "0" }.into(),
        _ => unreachable!("the scheduler rejects {d} storage"),
    }
}

/// Text safe to put inside a C comment or string literal.
fn comment_safe(s: &str) -> String {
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
    pub fn new(p: &'a KernelProgram, layout: &'a Layout, name: &'a str) -> Model<'a> {
        let persistent_base = HEADER_BYTES;
        let transient_base = persistent_base + layout.persistent_bytes.div_ceil(ALIGN) * ALIGN;
        Model {
            p,
            layout,
            name,
            persistent_base,
            transient_base,
        }
    }

    fn arena_bytes(&self) -> usize {
        self.transient_base + self.layout.transient_bytes
    }

    /// Byte offset of a buffer from the start of the arena.
    fn addr(&self, b: BufferId) -> usize {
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
            "/* Initializes params and optimizer state. normal() draws from a\n   generator seeded with `seed`. */"
        )
        .unwrap();
        writeln!(w, "{n}_model *{n}_create(void *arena, uint64_t seed);").unwrap();
        writeln!(
            w,
            "/* As {n}_create, but leaves params and optimizer state as they are\n   in the arena, for a caller that sets them all before the first step. */"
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

    pub fn source(&self) -> String {
        let n = self.name;
        let up = n.to_ascii_uppercase();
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
        writeln!(w, "#include \"{n}.h\"\n").unwrap();
        self.buffer_map(w);
        self.init_tables(w);
        if self.p.kernels.iter().any(|k| {
            parallel_rows(k).is_some()
                || matches!(&k.body, KernelBody::Gemm(g) if parallel_tiles(g))
        }) {
            writeln!(w, "FRUGL_POOL(pool_)\n").unwrap();
        }
        for (i, k) in self.p.kernels.iter().enumerate() {
            self.kernel(w, i, k);
        }
        self.tables(w);
        writeln!(
            w,
            "size_t {n}_arena_bytes(void)\n{{\n    return {up}_ARENA_BYTES;\n}}\n"
        )
        .unwrap();
        self.create(w);
        self.step(w);
        self.accessors(w);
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
                write!(
                    w,
                    "static const {} init_{}[{}] = {{",
                    storage_ty(buf.dtype),
                    b.0,
                    v.len()
                )
                .unwrap();
                for (i, x) in v.iter().enumerate() {
                    if i % 8 == 0 {
                        w.push_str("\n   ");
                    }
                    write!(w, " {},", literal(*x, buf.dtype)).unwrap();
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
        };
        match parallel_rows(k) {
            Some(rows) => {
                writeln!(
                    w,
                    "FRUGL_KERNEL void k{i}_rows(uint8_t *A_, long lo, long hi, int *status)\n{{"
                )
                .unwrap();
                body(w, true);
                writeln!(w, "}}\n").unwrap();
                writeln!(
                    w,
                    "FRUGL_KERNEL void k{i}(uint8_t *A_)\n{{\n    frugl_parallel(&pool_, k{i}_rows, A_, {rows});\n}}\n"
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
            let off = match m.offset {
                0 => String::new(),
                o => format!(" + {o}"),
            };
            writeln!(
                w,
                "    {q}float *{name} = ({q}float *)(A_ + {}){off};",
                self.addr(m.buf)
            )
            .unwrap();
        };
        ptr(w, "a", true, &g.a);
        ptr(w, "b", true, &g.b);
        ptr(w, "c", false, &g.c);
        let callee = if parallel_tiles(g) {
            "frugl_sgemm_split(&pool_, "
        } else {
            "frugl_sgemm("
        };
        let call = |p: &str| {
            let at = |m: &frugl_sched::Matrix| {
                if p.is_empty() || m.batch_stride == 0 {
                    String::new()
                } else {
                    format!(" + p * {}", m.batch_stride)
                }
            };
            format!(
                "{}{}, {}, {}, {}, {}, {}, a{}, {}, b{}, {}, {}, c{}, {});",
                callee,
                g.ta as u8,
                g.tb as u8,
                g.m,
                g.n,
                g.k,
                literal(g.alpha as f64, DType::F32),
                at(&g.a),
                g.a.ld,
                at(&g.b),
                g.b.ld,
                literal(g.beta as f64, DType::F32),
                at(&g.c),
                g.c.ld
            )
        };
        if rows {
            writeln!(w, "    long p;\n    (void)status;").unwrap();
            writeln!(w, "    for (p = lo; p < hi; p++)").unwrap();
            writeln!(w, "        {}", call("p")).unwrap();
        } else if g.batch == 1 {
            writeln!(w, "    {}", call("")).unwrap();
        } else {
            writeln!(w, "    long p;").unwrap();
            writeln!(w, "    for (p = 0; p < {}; p++)", g.batch).unwrap();
            writeln!(w, "        {}", call("p")).unwrap();
        }
    }

    /// The body of a loop kernel. With `rows`, the body of its rows
    /// function: the first outer loop runs from `lo` to `hi`, and index
    /// errors go to the `status` argument.
    fn loop_nest(&self, w: &mut String, l: &LoopNest, rows: bool) {
        // One pointer per buffer, writable if any store targets it.
        let mut bufs: BTreeMap<BufferId, bool> = BTreeMap::new();
        let mut indexed = false;
        for pass in &l.passes {
            for (_, inst) in &pass.insts {
                if let Inst::Load(a) = inst {
                    bufs.entry(a.buf).or_insert(false);
                    indexed |= a.index.is_some();
                }
            }
            for st in &pass.stores {
                bufs.insert(st.access.buf, true);
                indexed |= st.access.index.is_some();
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
        match (rows, indexed) {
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
                    Inst::Binary(_, x, y) => {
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
                "{}for (long i{k} = {lo}; i{k} < {hi}; i{k}++) {{",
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
                writeln!(w, "{}for (long i{k} = 0; i{k} < {n}; i{k}++) {{", ind(d)).unwrap();
                d += 1;
            }
            let pad = ind(d);
            for (r, inst) in &pass.insts {
                let rt = l.regs[r.index()];
                let rhs = match inst {
                    Inst::Load(a) => {
                        let at = self.access(w, &pad, a, nl, &mut ix);
                        match self.p.buffer(a.buf).dtype {
                            DType::Bool => format!("(int){at}"),
                            DType::BF16 => format!("frugl_bf16_load({at})"),
                            DType::F16 => format!("frugl_f16_load({at})"),
                            DType::I8 => format!("(float){at}"),
                            _ => at,
                        }
                    }
                    Inst::Const(v) => literal(*v, rt),
                    Inst::Index(k) => format!("(int32_t)i{k}"),
                    Inst::Unary(u, x) => unary(*u, *x),
                    Inst::Binary(b, x, y) => binary(*b, *x, *y),
                    Inst::Select(c, x, y) => format!("r{} ? r{} : r{}", c.0, x.0, y.0),
                    Inst::Cast(x) => cast(l.regs[x.index()], rt, *x),
                };
                writeln!(w, "{pad}{} r{} = {rhs};", reg_ty(rt), r.0).unwrap();
                if uses[r.index()] == 0 {
                    writeln!(w, "{pad}(void)r{};", r.0).unwrap();
                }
            }
            for red in &pass.reductions {
                let (a, v) = (red.acc.0, red.value.0);
                match red.op {
                    ReduceOp::Sum if red.wide => writeln!(w, "{pad}w{a} = w{a} + (double)r{v};"),
                    ReduceOp::Sum => writeln!(w, "{pad}r{a} = r{a} + r{v};"),
                    ReduceOp::Max => writeln!(w, "{pad}r{a} = fmaxf(r{a}, r{v});"),
                }
                .unwrap();
            }
            for st in &pass.stores {
                let at = self.access(w, &pad, &st.access, nl, &mut ix);
                let v = match self.p.buffer(st.access.buf).dtype {
                    DType::Bool => format!("(uint8_t)r{}", st.value.0),
                    DType::BF16 => format!("frugl_bf16_store(r{})", st.value.0),
                    DType::F16 => format!("frugl_f16_store(r{})", st.value.0),
                    DType::I8 => format!("frugl_i8_store(r{})", st.value.0),
                    _ => format!("r{}", st.value.0),
                };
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
        let mut terms = Vec::new();
        if a.offset != 0 {
            terms.push(a.offset.to_string());
        }
        for (k, &s) in a.strides.iter().enumerate() {
            match s {
                0 => {}
                1 => terms.push(format!("i{k}")),
                _ => terms.push(format!("i{k} * {s}")),
            }
        }
        if let Some(idx) = &a.index {
            writeln!(
                w,
                "{pad}long x{ix} = frugl_index(status, r{}, {});",
                idx.reg.0, idx.bound
            )
            .unwrap();
            match idx.stride {
                1 => terms.push(format!("x{ix}")),
                s => terms.push(format!("x{ix} * {s}")),
            }
            *ix += 1;
        }
        if terms.is_empty() {
            terms.push("0".into());
        }
        format!("{}[{}]", a.buf, terms.join(" + "))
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
            let text = match buf.init.as_ref().expect("persistent buffers have an init") {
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
            "{n}_model *{n}_create_uninit(void *arena)\n{{\n    memset(arena, 0, {HEADER_BYTES});\n    return ({n}_model *)arena;\n}}\n"
        )
        .unwrap();
        writeln!(w, "{n}_model *{n}_create(void *arena, uint64_t seed)\n{{").unwrap();
        writeln!(w, "    uint8_t *A_ = (uint8_t *)arena;").unwrap();
        if body.contains("for (i") {
            writeln!(w, "    long i;").unwrap();
        }
        if rng {
            writeln!(w, "    frugl_rng rng = frugl_rng_seed(seed);").unwrap();
        } else {
            writeln!(w, "    (void)seed;").unwrap();
        }
        writeln!(w, "    {n}_create_uninit(A_);").unwrap();
        w.push_str(&body);
        writeln!(w, "    return ({n}_model *)arena;\n}}\n").unwrap();
    }

    fn step(&self, w: &mut String) {
        let n = self.name;
        let up = n.to_ascii_uppercase();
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
        for i in 0..self.p.kernels.len() {
            writeln!(w, "    k{i}(A_);").unwrap();
        }
        writeln!(w, "    if (*(int *)A_ != FRUGL_OK)\n        return NAN;").unwrap();
        match self.loss() {
            Some(b) => writeln!(w, "    return *(const float *)(A_ + {});", self.addr(b)),
            None => writeln!(w, "    return 0.0f;"),
        }
        .unwrap();
        writeln!(w, "}}\n").unwrap();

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

/// The number of rows of `k` to split over the thread pool, if it has enough
/// work: the first outer iterations of a loop kernel whose outer iterations
/// are independent, or the batches of a GEMM.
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
    }
}

/// Whether `g` is a single GEMM, not a batch of them, with enough work to
/// split its tiles over the thread pool.
fn parallel_tiles(g: &Gemm) -> bool {
    g.batch == 1 && g.m * g.n * g.k >= PARALLEL_MIN_FLOPS
}

fn uses_of_access(a: &Access, uses: &mut [usize]) {
    if let Some(i) = &a.index {
        uses[i.reg.index()] += 1;
    }
}

fn unary(u: UnaryOp, x: Reg) -> String {
    let x = format!("r{}", x.0);
    match u {
        UnaryOp::Neg => format!("-{x}"),
        UnaryOp::Abs => format!("fabsf({x})"),
        UnaryOp::Exp => format!("expf({x})"),
        UnaryOp::Log => format!("logf({x})"),
        UnaryOp::Sqrt => format!("sqrtf({x})"),
        UnaryOp::Rsqrt => format!("1.0f / sqrtf({x})"),
        UnaryOp::Recip => format!("1.0f / {x}"),
        UnaryOp::Tanh => format!("tanhf({x})"),
        UnaryOp::Sin => format!("sinf({x})"),
        UnaryOp::Cos => format!("cosf({x})"),
    }
}

fn binary(b: BinaryOp, x: Reg, y: Reg) -> String {
    let (x, y) = (format!("r{}", x.0), format!("r{}", y.0));
    let infix = |op: &str| format!("{x} {op} {y}");
    match b {
        BinaryOp::Add => infix("+"),
        BinaryOp::Sub => infix("-"),
        BinaryOp::Mul => infix("*"),
        BinaryOp::Div => infix("/"),
        BinaryOp::Max => format!("fmaxf({x}, {y})"),
        BinaryOp::Min => format!("fminf({x}, {y})"),
        BinaryOp::Pow => format!("powf({x}, {y})"),
        BinaryOp::Eq => infix("=="),
        BinaryOp::Ne => infix("!="),
        BinaryOp::Lt => infix("<"),
        BinaryOp::Le => infix("<="),
        BinaryOp::Gt => infix(">"),
        BinaryOp::Ge => infix(">="),
    }
}

/// Conversion between compute types with the rules of `Op::Cast`.
fn cast(from: DType, to: DType, x: Reg) -> String {
    let x = format!("r{}", x.0);
    match (from, to) {
        (a, b) if a == b => x,
        (DType::F32, DType::I32) => format!("frugl_f2i({x})"),
        (DType::F32, DType::Bool) => format!("{x} != 0.0f"),
        (DType::I32, DType::Bool) => format!("{x} != 0"),
        (_, DType::F32) => format!("(float){x}"),
        (DType::Bool, DType::I32) => format!("(int32_t){x}"),
        _ => unreachable!("cast from {from} to {to}"),
    }
}
