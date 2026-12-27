//! The WGSL of a loop kernel.

use crate::{GROUP, Launch, inner};
use frugl_codegen_c::expr::literal;
use frugl_ir::{BinaryOp, DType, ReduceOp, UnaryOp};
use frugl_sched::{Access, BufferId, Inst, KernelProgram, LoopNest, Pass, Reg};
use std::fmt::Write;

/// The pairs of a buffer and an offset that a kernel reaches, in order of
/// first use. The start of pair `k` is `b{k}`, so the text does not depend on
/// where buffers live.
type Starts = Vec<(BufferId, isize)>;

struct Writer<'p> {
    p: &'p KernelProgram,
    l: &'p LoopNest,
    starts: Starts,
    w: String,
    /// Runtime indices checked so far, each a local `x{n}`.
    checked: usize,
}

/// The text of `l` and where its buffers start, in elements.
pub fn kernel(p: &KernelProgram, addr: &[u64], l: &LoopNest, launch: Launch) -> (String, Vec<u64>) {
    let mut starts = Starts::new();
    for a in l.passes.iter().flat_map(Pass::accesses) {
        if !starts.contains(&(a.buf, a.offset)) {
            starts.push((a.buf, a.offset));
        }
    }
    let at = |&(b, offset): &(BufferId, isize)| {
        (addr[b.index()] / 4)
            .checked_add_signed(offset as i64)
            .expect("an offset in its buffer")
    };
    let at = starts.iter().map(at).collect();
    let mut w = Writer {
        p,
        l,
        starts,
        w: String::new(),
        checked: 0,
    };
    match launch {
        Launch::Each => w.in_order(&[&l.outer[..], &l.passes[0].inner[..]].concat(), 0),
        Launch::Rows => w.rows(),
        Launch::Scatter => w.scatter(),
        Launch::Threads => w.in_order(&l.outer, 0),
        Launch::Serial => w.in_order(&[], l.outer.len()),
    }
    (w.w, at)
}

const ARGS: &str = "@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) l: u32";

impl Writer<'_> {
    /// Starts `main`, with `t` as the number of the workgroup, or of the
    /// invocation if `each`, which ends if it is not below `n`.
    fn main(&mut self, n: usize, each: bool) {
        let t = match each {
            true => format!("(w.y * nw.x + w.x) * {GROUP}u + l"),
            false => "w.y * nw.x + w.x".into(),
        };
        write!(
            self.w,
            "\n@compute @workgroup_size({GROUP})\nfn main({ARGS}) {{\n  let t = i32({t});\n  if (t >= {n}) {{ return; }}\n"
        )
        .unwrap();
        for k in 0..self.starts.len() {
            writeln!(self.w, "  let b{k} = at({k}u);").unwrap();
        }
    }

    /// Defines the loop indices from `first` on as the digits of `v` in the
    /// radix of `extents`.
    fn digits(&mut self, pad: &str, v: &str, extents: &[usize], first: usize) {
        for (k, &n) in extents.iter().enumerate() {
            let below: usize = extents[k + 1..].iter().product();
            let mut d = v.to_string();
            if below > 1 {
                d = format!("{d} / {below}");
            }
            if n == 1 {
                d = "0".into();
            } else if k > 0 {
                d = format!("{d} % {n}");
            }
            writeln!(self.w, "{pad}let i{} = {d};", first + k).unwrap();
        }
    }

    /// The index in `mem` of the element that `a` reaches.
    fn element(&mut self, pad: &str, a: &Access) -> String {
        let at = (a.buf, a.offset);
        let k = self.starts.iter().position(|s| *s == at).unwrap();
        let mut e = format!("b{k}{}", strided(&a.strides));
        if let Some(ix) = &a.index {
            let x = self.checked;
            self.checked += 1;
            writeln!(
                self.w,
                "{pad}let x{x} = frugl_index(r{}, {});",
                ix.reg.0, ix.bound
            )
            .unwrap();
            write!(e, " + x{x} * {}", ix.stride).unwrap();
        }
        e
    }

    /// The f32 or i32 in memory that `a` reaches.
    fn load(&mut self, pad: &str, a: &Access) -> String {
        let e = self.element(pad, a);
        let ty = ty(self.p.buffer(a.buf).dtype);
        format!("bitcast<{ty}>(mem[{e}])")
    }

    fn inst(&mut self, pad: &str, r: Reg, i: &Inst) {
        let regs = &self.l.regs;
        let to = regs[r.index()];
        let value = match i {
            Inst::Load(a) => self.load(pad, a),
            Inst::Const(v) => constant(*v, to),
            Inst::Index(k) => format!("i{k}"),
            Inst::Unary(u, x) => unary(*u, x.0),
            Inst::Binary(b, x, y) => binary(*b, regs[x.index()], x.0, y.0),
            Inst::Select(c, x, y) => format!("select(r{}, r{}, r{})", y.0, x.0, c.0),
            Inst::Cast(x) if (regs[x.index()], to) == (DType::F32, DType::I32) => {
                format!("frugl_int(r{})", x.0)
            }
            Inst::Cast(x) => format!("{}(r{})", ty(to), x.0),
            Inst::Random {
                seed,
                run,
                step,
                strides,
            } => format!(
                "frugl_random({seed}u, r{}, r{}, 0{})",
                run.0,
                step.0,
                strided(strides)
            ),
        };
        writeln!(self.w, "{pad}let r{} = {value};", r.0).unwrap();
    }

    /// One iteration of `pass`: its instructions, its reductions into `r{acc}`
    /// and its stores.
    fn iteration(&mut self, pad: &str, pass: &Pass) {
        for (r, i) in &pass.insts {
            self.inst(pad, *r, i);
        }
        for red in &pass.reductions {
            let (a, v) = (red.acc.0, red.value.0);
            let sum = join(red.op, &format!("r{a}"), &format!("r{v}"));
            writeln!(self.w, "{pad}r{a} = {sum};").unwrap();
        }
        for s in &pass.stores {
            let e = self.element(pad, &s.access);
            let mut v = format!("r{}", s.value.0);
            if s.accumulate {
                v = format!("bitcast<f32>(mem[{e}]) + {v}");
            }
            writeln!(self.w, "{pad}mem[{e}] = bitcast<u32>({v});").unwrap();
        }
    }

    /// Declares what the reductions of `pass` add to.
    fn accumulators(&mut self, pad: &str, pass: &Pass) {
        for red in &pass.reductions {
            let from = match red.op {
                ReduceOp::Sum => "0.0f",
                ReduceOp::Max => "-0x1.fffffep+127f",
            };
            writeln!(self.w, "{pad}var r{} = {from};", red.acc.0).unwrap();
        }
    }

    /// One invocation per iteration of `split`, which are the first loops. It
    /// runs `outer` more loops, the passes and what is left of their inner
    /// loops in order.
    fn in_order(&mut self, split: &[usize], outer: usize) {
        let l = self.l;
        self.main(split.iter().product(), true);
        self.digits("  ", "t", split, 0);
        let mut pad = "  ".to_string();
        let open = |w: &mut String, pad: &mut String, k: usize, n: usize| {
            writeln!(w, "{pad}for (var i{k} = 0; i{k} < {n}; i{k}++) {{").unwrap();
            pad.push_str("  ");
        };
        for (k, &n) in l.outer.iter().enumerate().take(outer) {
            open(&mut self.w, &mut pad, k, n);
        }
        for pass in &l.passes {
            self.accumulators(&pad, pass);
            let mut deep = pad.clone();
            let first = l.outer.len();
            for (k, &n) in pass.inner.iter().enumerate() {
                if first + k >= split.len() {
                    open(&mut self.w, &mut deep, first + k, n);
                }
            }
            self.iteration(&deep, pass);
            self.close(&mut deep, pad.len());
        }
        self.close(&mut pad, 0);
    }

    /// Ends blocks until `pad` has the length `to`.
    fn close(&mut self, pad: &mut String, to: usize) {
        while pad.len() > to {
            pad.truncate(pad.len() - 2);
            writeln!(self.w, "{pad}}}").unwrap();
        }
    }

    /// A workgroup per outer iteration. Invocation `l` runs the iterations
    /// `l`, `l + GROUP`, ... of each pass. They wait for each other between
    /// passes. To combine a sum, each of 8 invocations adds the partial sums
    /// of 8 and then all add these 8 in the same order.
    fn rows(&mut self) {
        let l = self.l;
        writeln!(self.w, "var<workgroup> part: array<f32, {GROUP}>;").unwrap();
        writeln!(self.w, "var<workgroup> eight: array<f32, 8>;").unwrap();
        for op in [ReduceOp::Sum, ReduceOp::Max] {
            let mut reductions = l.passes.iter().flat_map(|pass| &pass.reductions);
            if reductions.any(|r| r.op == op) {
                let part = join(op, "v", "part[l * 8u + i]");
                let eight = join(op, "v", "eight[i]");
                writeln!(
                    self.w,
                    "fn combine_{op:?}(l: u32, x: f32) -> f32 {{
  part[l] = x;
  workgroupBarrier();
  if (l < 8u) {{
    var v = part[l * 8u];
    for (var i = 1u; i < 8u; i++) {{ v = {part}; }}
    eight[l] = v;
  }}
  workgroupBarrier();
  var v = eight[0];
  for (var i = 1u; i < 8u; i++) {{ v = {eight}; }}
  workgroupBarrier();
  return v;
}}"
                )
                .unwrap();
            }
        }
        self.main(l.outer.iter().product(), false);
        self.digits("  ", "t", &l.outer, 0);
        for (i, pass) in l.passes.iter().enumerate() {
            self.accumulators("  ", pass);
            let n = inner(pass);
            writeln!(self.w, "  for (var n = i32(l); n < {n}; n += {GROUP}) {{").unwrap();
            self.digits("    ", "n", &pass.inner, l.outer.len());
            self.iteration("    ", pass);
            writeln!(self.w, "  }}").unwrap();
            for red in &pass.reductions {
                let a = red.acc.0;
                writeln!(self.w, "  r{a} = combine_{:?}(l, r{a});", red.op).unwrap();
            }
            if i + 1 < l.passes.len() && !pass.stores.is_empty() {
                writeln!(self.w, "  storageBarrier();").unwrap();
            }
        }
        writeln!(self.w, "}}").unwrap();
    }

    /// A scatter_add with a workgroup per column. Each invocation reads every
    /// index and adds the rows that go to its share of the table, in order.
    fn scatter(&mut self) {
        let l = self.l;
        let (add, first) = l.passes.split_last().expect("a scatter_add has a pass");
        let at = add.stores[0]
            .access
            .index
            .as_ref()
            .expect("it stores at an index");
        self.main(l.outer.iter().product(), false);
        self.digits("  ", "t", &l.outer, 0);
        for pass in first {
            let (k, n) = (l.outer.len(), at.bound);
            writeln!(
                self.w,
                "  for (var i{k} = i32(l); i{k} < {n}; i{k} += {GROUP}) {{"
            )
            .unwrap();
            self.iteration("    ", pass);
            writeln!(self.w, "  }}").unwrap();
        }
        writeln!(self.w, "  for (var n = 0; n < {}; n++) {{", inner(add)).unwrap();
        self.digits("    ", "n", &add.inner, l.outer.len());
        let (index, rest) = add.insts.iter().cloned().partition(|(r, _)| *r == at.reg);
        let index: Vec<_> = index;
        self.inst("    ", at.reg, &index[0].1);
        writeln!(
            self.w,
            "    if (u32(r{}) % {GROUP}u != l) {{ continue; }}",
            at.reg.0
        )
        .unwrap();
        let rest = Pass {
            insts: rest,
            ..add.clone()
        };
        self.iteration("    ", &rest);
        writeln!(self.w, "  }}\n}}").unwrap();
    }
}

fn ty(d: DType) -> &'static str {
    match d {
        DType::F32 => "f32",
        DType::I32 => "i32",
        DType::Bool => "bool",
        _ => unreachable!("registers are f32, i32 or bool"),
    }
}

/// The terms `+ i{k} * strides[k]` of the loop indices with a stride.
fn strided(strides: &[isize]) -> String {
    let term = |(k, &s): (usize, &isize)| match s {
        0 => String::new(),
        1 => format!(" + i{k}"),
        _ => format!(" + i{k} * {s}"),
    };
    strides.iter().enumerate().map(term).collect()
}

fn constant(v: f64, d: DType) -> String {
    match d {
        // WGSL has no infinity (see frugl_rt.wgsl).
        DType::F32 if v as f32 >= f32::MAX => "0x1.fffffep+127f".into(),
        DType::F32 if v as f32 <= f32::MIN => "-0x1.fffffep+127f".into(),
        DType::F32 => literal(v, d),
        DType::I32 => format!("i32({})", v as i32),
        _ => (v != 0.0).to_string(),
    }
}

fn unary(u: UnaryOp, x: u32) -> String {
    match u {
        UnaryOp::Neg => format!("-r{x}"),
        UnaryOp::Abs => format!("abs(r{x})"),
        UnaryOp::Exp => format!("frugl_exp(r{x})"),
        UnaryOp::Log => format!("frugl_log(r{x})"),
        UnaryOp::Sqrt => format!("sqrt(r{x})"),
        UnaryOp::Rsqrt => format!("1.0f / sqrt(r{x})"),
        UnaryOp::Recip => format!("1.0f / r{x}"),
        UnaryOp::Tanh => format!("frugl_tanh(r{x})"),
        UnaryOp::Sin => format!("frugl_sin(r{x}, 0u)"),
        UnaryOp::Cos => format!("frugl_sin(r{x}, 1u)"),
    }
}

fn binary(b: BinaryOp, d: DType, x: u32, y: u32) -> String {
    let op = match b {
        BinaryOp::Max => return format!("max(r{x}, r{y})"),
        BinaryOp::Min => return format!("min(r{x}, r{y})"),
        BinaryOp::Pow if d == DType::F32 => return format!("frugl_pow(r{x}, r{y})"),
        BinaryOp::Pow => unreachable!("pow is of floats"),
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Eq => "==",
        BinaryOp::Ne => "!=",
        BinaryOp::Lt => "<",
        BinaryOp::Le => "<=",
        BinaryOp::Gt => ">",
        BinaryOp::Ge => ">=",
    };
    format!("r{x} {op} r{y}")
}

fn join(op: ReduceOp, x: &str, y: &str) -> String {
    match op {
        ReduceOp::Sum => format!("{x} + {y}"),
        ReduceOp::Max => format!("max({x}, {y})"),
    }
}
