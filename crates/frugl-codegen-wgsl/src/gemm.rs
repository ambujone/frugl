//! The GEMM: each invocation computes a 4x4 block of C.

use crate::{GROUP, Mem, memory, narrow};
use frugl_codegen_c::expr::literal;
use frugl_ir::DType;
use frugl_sched::{Gemm, KernelProgram, Matrix};

/// The values of four codes of a q8 or q4 weight in one word, and of the bf16
/// or f16 numbers in two.
const FOURS: &str = "
fn four_q8(w: u32) -> vec4<f32> {
  return vec4<f32>(f32(frugl_i8(w, 0)), f32(frugl_i8(w, 1)), f32(frugl_i8(w, 2)), f32(frugl_i8(w, 3)));
}
fn four_q4(w: u32) -> vec4<f32> {
  return vec4<f32>(f32(i32(w & 15u) - 8), f32(i32((w >> 8u) & 15u) - 8),
    f32(i32((w >> 16u) & 15u) - 8), f32(i32((w >> 24u) & 15u) - 8));
}
fn four_bf16(a: u32, b: u32) -> vec4<f32> {
  return vec4<f32>(bitcast<f32>(a << 16u), bitcast<f32>(a & 0xffff0000u),
    bitcast<f32>(b << 16u), bitcast<f32>(b & 0xffff0000u));
}
fn four_f16(a: u32, b: u32) -> vec4<f32> {
  return vec4<f32>(frugl_f16(a, 0), frugl_f16(a, 1), frugl_f16(b, 0), frugl_f16(b, 1));
}
";

/// An operand as the kernel reads it.
struct Operand<'g> {
    name: &'static str,
    m: &'g Matrix,
    /// Its rows and columns as stored.
    rows: usize,
    cols: usize,
    /// The place of its first number in the table. An f32 matrix has the word
    /// of its first element there. Any other has the first word of its buffer,
    /// the first one of its scales and the element that it starts at.
    first: usize,
    /// The batch as the operand counts it.
    batch: &'static str,
}

impl Operand<'_> {
    fn numbers(p: &KernelProgram, addr: &[u64], m: &Matrix) -> Vec<u64> {
        let (word, b) = (addr[m.buf.index()] / 4, p.buffer(m.buf));
        match m.dtype {
            DType::F32 => vec![word + m.offset as u64],
            d => {
                let scales = match d.is_quantized() {
                    true => word + d.code_bytes(b.elems) / 4,
                    false => word,
                };
                vec![word, scales, m.offset as u64]
            }
        }
    }

    /// A function `load_a(p, r, c)` with the four numbers from `(r, c)` on of
    /// batch `p`, with zeros past the edges unless every size fills `vectors`.
    fn load(&self, vectors: bool) -> String {
        let (name, k, m) = (self.name, self.first, self.m);
        let d = m.dtype;
        let at = format!("p * {} + r * {} + c", m.batch_stride, m.ld);
        let head = format!("fn load_{name}(p: i32, r: i32, c: i32) -> vec4<f32> {{\n");
        if d == DType::F32 && vectors {
            let v = format!("bitcast<vec4<f32>>(mem4[(at({k}u) + {at}) / 4])");
            return format!("{head}  return {v};\n}}\n");
        }
        let starts = format!(
            "  let words = at({k}u);\n  let scales = at({}u);\n  let j = at({}u) + {at};\n",
            k + 1,
            k + 2
        );
        if vectors {
            let two = "word(words + j / 2), word(words + j / 2 + 1)";
            let scale = "frugl_bf16(word(scales + j / 64), j / 32)";
            let v = match d {
                DType::BF16 => format!("four_bf16({two})"),
                DType::F16 => format!("four_f16({two})"),
                DType::Q8 => format!("{scale} * four_q8(word(words + j / 4))"),
                DType::Q4 => format!(
                    "{scale} * four_q4(word(words + j / 32 * 4 + j % 16 / 4) >> (u32((j >> 4u) & 1) * 4u))"
                ),
                DType::Ternary | DType::Fp4 => {
                    let one = |i| narrow(d, "words", "scales", &format!("(j + {i})"));
                    format!("vec4<f32>({})", [0, 1, 2, 3].map(one).join(", "))
                }
                _ => unreachable!("no matmul reads {d}"),
            };
            return format!("{head}{starts}  return {v};\n}}\n");
        }
        let one = |i: usize| {
            let v = match d {
                DType::F32 => format!("bitcast<f32>(word(at({k}u) + {at} + {i}))"),
                _ => narrow(d, "words", "scales", &format!("(j + {i})")),
            };
            format!("  if (c + {i} < {}) {{ v[{i}] = {v}; }}\n", self.cols)
        };
        format!(
            "{head}  var v = vec4<f32>();\n  if (r >= {}) {{ return v; }}\n{}{}  return v;\n}}\n",
            self.rows,
            if d == DType::F32 { "" } else { &starts },
            (0..4).map(one).collect::<String>()
        )
    }

    /// The four rows from `along` on, each at `across`.
    fn four(&self, along: &str, across: &str) -> String {
        let row = |j| {
            format!(
                "load_{}({}, {along} + {j}, {across})",
                self.name, self.batch
            )
        };
        let rows: Vec<_> = (0..4).map(row).collect();
        format!("mat4x4<f32>({})", rows.join(", "))
    }
}

/// The text of `g`, the numbers of its table and its workgroups.
///
/// Four rows of A and four columns of B meet in a 4x4 product at each step
/// of k, which goes up by 4. If every size, offset and row length is a
/// multiple of 4 all loads are vectors. If not, the same text loads
/// four numbers one by one, with zeros past the edges.
///
/// Attention over a cache that is filled up to a position stops there: a
/// block past the limit on the columns of C ends at once, and k ends with the
/// step that holds its limit, since the elements of A past it are zeros.
pub fn kernel(p: &KernelProgram, addr: &[u64], g: &Gemm) -> (String, Vec<u64>, usize) {
    assert!(g.factors.is_none(), "only CUDA has these");
    let ops = [&g.a, &g.b, &g.c];
    let sizes = [g.m, g.n, g.k].into_iter();
    let vectors = (sizes.chain(ops.iter().flat_map(|m| [m.offset, m.ld, m.batch_stride])))
        .all(|n| n.is_multiple_of(4))
        && ops.iter().all(|m| addr[m.buf.index()].is_multiple_of(16));
    let stored = |t: bool, rows: usize, cols: usize| if t { (cols, rows) } else { (rows, cols) };
    let mut table = Vec::new();
    let mut operand = |name, m, (rows, cols), batch| {
        let first = table.len();
        table.extend(Operand::numbers(p, addr, m));
        Operand {
            name,
            m,
            rows,
            cols,
            first,
            batch,
        }
    };
    let picked = if g.pick.is_some() { "picked" } else { "p" };
    let a = operand("a", &g.a, stored(g.ta, g.m, g.k), "p");
    let b = operand("b", &g.b, stored(g.tb, g.k, g.n), picked);
    let c = operand("c", &g.c, (g.m, g.n), "p");

    let mut w = memory(if vectors { Mem::Vectors } else { Mem::Words });
    if vectors && [&g.a, &g.b].iter().any(|m| m.dtype != DType::F32) {
        w += FOURS;
    }
    w += &a.load(vectors);
    w += &b.load(vectors);
    if g.beta != 0.0 {
        w += &c.load(vectors);
    }
    let (m, n) = (g.m, g.n);
    let (down, over) = (m.div_ceil(4), n.div_ceil(4));
    let blocks = g.batch * down * over;
    w += &format!(
        "
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) l: u32) {{
  let t = i32((w.y * nw.x + w.x) * {GROUP}u + l);
  if (t >= {blocks}) {{ return; }}
  let p = t / {};
  let r = t / {over} % {down} * 4;
  let c = t % {over} * 4;
",
        down * over
    );
    // How far a dimension of `size` is filled.
    let mut filled = |l: &frugl_sched::Limit, size: usize| {
        table.push(addr[l.buf.index()] / 4 + l.offset as u64);
        format!(
            "clamp(bitcast<i32>(word(at({}u))), -1, {size} - 1) + 1",
            table.len() - 1
        )
    };
    if let Some(l) = &g.n_limit {
        w += &format!("  if (c >= {}) {{ return; }}\n", filled(l, n));
    }
    let k = match &g.k_limit {
        Some(l) => {
            w += &format!("  let end = {};\n", filled(l, g.k));
            "end".to_string()
        }
        None => g.k.to_string(),
    };
    if let Some(i) = &g.pick {
        table.push(addr[i.buf.index()] / 4 + i.offset as u64);
        w += &format!(
            "  let picked = frugl_index(bitcast<i32>(word(at({}u) + p * {})), {});\n",
            table.len() - 1,
            i.stride,
            i.bound
        );
    }
    // `a` has the rows of op(A) as its columns and `b` turns such a row into
    // one of C, so `b * a` has the rows of the block as its columns.
    let a = match g.ta {
        true => format!("transpose({})", a.four("k", "r")),
        false => a.four("r", "k"),
    };
    let b = match g.tb {
        true => format!("transpose({})", b.four("c", "k")),
        false => b.four("k", "c"),
    };
    let f32 = |v: f32| literal(v as f64, DType::F32);
    let mut value = String::from("sum[j]");
    if g.alpha != 1.0 {
        value = format!("{} * {value}", f32(g.alpha));
    }
    if g.beta != 0.0 {
        value = format!("{value} + {} * load_c(p, r + j, c)", f32(g.beta));
    }
    let start = format!(
        "at({}u) + p * {} + (r + j) * {} + c",
        c.first, g.c.batch_stride, g.c.ld
    );
    let store = if vectors {
        format!("    mem4[({start}) / 4] = bitcast<vec4<u32>>({value});\n")
    } else {
        format!(
            "    if (r + j >= {m}) {{ break; }}\n    let v = {value};\n    let i = {start};\n    \
             for (var q = 0; q < 4 && c + q < {n}; q++) {{ put(i + q, bitcast<u32>(v[q])); }}\n"
        )
    };
    w += &format!(
        "  var sum = mat4x4<f32>();
  for (var k = 0; k < {k}; k += 4) {{
    sum += {b} * {a};
  }}
  for (var j = 0; j < 4; j++) {{
{store}  }}
}}
"
    );
    (w, table, blocks.div_ceil(GROUP))
}
