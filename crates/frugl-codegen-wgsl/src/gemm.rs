//! The GEMM: each invocation computes a 4x4 block of C.

use crate::GROUP;
use frugl_codegen_c::expr::literal;
use frugl_ir::DType;
use frugl_sched::{Gemm, Matrix};

/// The text of `g`, the starts of A, B and C, and its workgroups.
///
/// Four rows of A and four columns of B meet in a 4x4 product at each step
/// of k, which goes up by 4. If every size, offset and row length is a
/// multiple of 4 all loads are vectors. If not, the same text loads
/// four numbers one by one, with zeros past the edges.
pub fn kernel(addr: &[u64], g: &Gemm) -> (String, Vec<u64>, usize) {
    let ops = [&g.a, &g.b, &g.c];
    let sizes = [g.m, g.n, g.k].into_iter();
    let vectors = (sizes.chain(ops.iter().flat_map(|m| [m.offset, m.ld, m.batch_stride])))
        .all(|n| n.is_multiple_of(4))
        && ops.iter().all(|m| addr[m.buf.index()].is_multiple_of(16));
    let unit = if vectors { 16 } else { 4 };
    let at = |m: &&Matrix| (addr[m.buf.index()] + 4 * m.offset as u64) / unit;
    // The rows and columns of an operand as stored.
    let stored = |t: bool, rows: usize, cols: usize| if t { (cols, rows) } else { (rows, cols) };
    let load = |name: &str, k: usize, m: &Matrix, (rows, cols): (usize, usize)| {
        let first = format!("at({k}u) + p * {} + r * {} + c", m.batch_stride, m.ld);
        if vectors {
            let first = format!("at({k}u) + (p * {} + r * {} + c) / 4", m.batch_stride, m.ld);
            return format!(
                "fn {name}(p: i32, r: i32, c: i32) -> vec4<f32> {{ return mem4[{first}]; }}\n"
            );
        }
        let one =
            |j| format!("  if (c + {j} < {cols}) {{ v[{j}] = bitcast<f32>(mem[i + {j}]); }}\n");
        format!(
            "fn {name}(p: i32, r: i32, c: i32) -> vec4<f32> {{\n  var v = vec4<f32>();\n  \
             if (r >= {rows}) {{ return v; }}\n  let i = {first};\n{}  return v;\n}}\n",
            (0..4).map(one).collect::<String>()
        )
    };
    let four = |name: &str, along: &str, across: &str| {
        let row = |j| format!("{name}(p, {along} + {j}, {across})");
        format!(
            "mat4x4<f32>({})",
            (0..4).map(row).collect::<Vec<_>>().join(", ")
        )
    };
    // `a` has the rows of op(A) as its columns and `b` turns such a row into
    // one of C, so `b * a` has the rows of the block as its columns.
    let a = match g.ta {
        true => format!("transpose({})", four("load_a", "k", "r")),
        false => four("load_a", "r", "k"),
    };
    let b = match g.tb {
        true => format!("transpose({})", four("load_b", "c", "k")),
        false => four("load_b", "k", "c"),
    };
    let f32 = |v: f32| literal(v as f64, DType::F32);
    let mut value = String::from("sum[j]");
    if g.alpha != 1.0 {
        value = format!("{} * {value}", f32(g.alpha));
    }
    if g.beta != 0.0 {
        value = format!("{value} + {} * load_c(p, r + j, c)", f32(g.beta));
    }
    let (m, n) = (g.m, g.n);
    let start = format!(
        "at(2u) + p * {} + (r + j) * {} + c",
        g.c.batch_stride, g.c.ld
    );
    let store = if vectors {
        format!(
            "    mem4[at(2u) + (p * {} + (r + j) * {} + c) / 4] = {value};\n",
            g.c.batch_stride, g.c.ld
        )
    } else {
        format!(
            "    if (r + j >= {m}) {{ break; }}\n    let v = {value};\n    let i = {start};\n    \
             for (var q = 0; q < 4 && c + q < {n}; q++) {{ mem[i + q] = bitcast<u32>(v[q]); }}\n"
        )
    };
    let (down, over) = (m.div_ceil(4), n.div_ceil(4));
    let load_c = match g.beta {
        0.0 => String::new(),
        _ => load("load_c", 2, &g.c, (m, n)),
    };
    let text = format!(
        "{}{}{load_c}
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) l: u32) {{
  let t = i32((w.y * nw.x + w.x) * {GROUP}u + l);
  if (t >= {}) {{ return; }}
  let p = t / {};
  let r = t / {over} % {down} * 4;
  let c = t % {over} * 4;
  var sum = mat4x4<f32>();
  for (var k = 0; k < {}; k += 4) {{
    sum += {b} * {a};
  }}
  for (var j = 0; j < 4; j++) {{
{store}  }}
}}
",
        load("load_a", 0, &g.a, stored(g.ta, m, g.k)),
        load("load_b", 1, &g.b, stored(g.tb, g.k, n)),
        g.batch * down * over,
        down * over,
        g.k,
    );
    let blocks = g.batch * down * over;
    (text, ops.iter().map(at).collect(), blocks.div_ceil(GROUP))
}
