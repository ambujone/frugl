//! A model that predicts as one C file for a microcontroller, with its
//! header. The weights are constants in flash and every other value has a
//! fixed place in one static buffer. The file includes only headers that a
//! compiler has without an operating system and calls no function of a math
//! library, so its results are the interpreter's on every chip.

use crate::expr::storage_ty;
use crate::{RUNTIME, c_ident, comment_safe, emit};
use frugl_ir::DType;
use frugl_sched::{BufKind, BufferId, KernelBody, KernelProgram, Layout};
use std::collections::HashMap;
use std::fmt::Write;

/// What a chip runs.
pub struct Chip<'a> {
    /// Names the files, the function and the start of every other name.
    pub name: &'a str,
    pub program: &'a KernelProgram,
    /// The places of the values that a call computes.
    pub layout: &'a Layout,
    /// The bytes of each param, in the order of the program's params.
    pub weights: &'a [Vec<u8>],
    /// The values that the function gives.
    pub output: BufferId,
    /// Whether the function takes the inputs, a token and its position, as
    /// numbers. Otherwise the caller writes them to the buffer.
    pub by_value: bool,
    /// The character of each token, if a token is one.
    pub chars: &'a [char],
}

/// The files of a [`Chip`] and the memory they take.
pub struct ChipSource {
    pub files: [(String, String); 2],
    /// The static buffer.
    pub ram: u64,
    /// The weights, without the code.
    pub flash: u64,
}

/// The headers that the C file includes, which its own must not hide.
pub const HEADERS: [&str; 5] = ["float", "math", "stddef", "stdint", "string"];

/// The buffer starts with the status of a call.
const STATUS_BYTES: u64 = 4;

/// Places that hold a value of 4 bytes.
fn aligned(n: u64) -> u64 {
    n.next_multiple_of(4)
}

/// The bytes of the static buffer of a model with `p` placed by `layout`:
/// the status, the values of a call and the states.
pub fn ram(p: &KernelProgram, layout: &Layout) -> u64 {
    let state = |b: &&BufferId| p.buffer(**b).kind == BufKind::State;
    let states = p.persistent.iter().filter(state);
    let bytes: u64 = states.map(|&b| aligned(p.buffer(b).bytes())).sum();
    STATUS_BYTES + aligned(layout.transient_bytes) + bytes
}

/// The header and the C file of `c`.
pub fn source(c: &Chip) -> ChipSource {
    let (p, name) = (c.program, c.name);
    let mut at: Vec<u64> = (c.layout.place.iter())
        .map(|p| STATUS_BYTES + p.1)
        .collect();
    let mut ram = STATUS_BYTES + aligned(c.layout.transient_bytes);
    let mut flash = Vec::new();
    let mut weights = c.weights.iter();
    let mut states = false;
    for &b in &p.persistent {
        if p.buffer(b).kind == BufKind::State {
            at[b.index()] = ram;
            ram += aligned(p.buffer(b).bytes());
            states = true;
            continue;
        }
        let bytes = weights.next().expect("the bytes of every param");
        assert_eq!(bytes.len() as u64, p.buffer(b).bytes());
        at[b.index()] = emit::FLASH + flash.len() as u64;
        flash.extend(bytes);
        flash.resize(flash.len().next_multiple_of(4), 0);
    }

    let mut functions: HashMap<String, String> = HashMap::new();
    let (mut kernels, mut calls) = (String::new(), String::new());
    let model = emit::Model::on_chip(p, c.layout, at.clone());
    let mut products: Vec<DType> = Vec::new();
    for (i, k) in p.kernels.iter().enumerate() {
        let (function, call) = model.chip_kernel(k);
        let mut called = "";
        if let Some(text) = function {
            called = functions.entry(text).or_insert_with_key(|text| {
                let f = format!("k{i}");
                let text = text.replace("sqrtf(", "frugl_sqrtf(");
                kernels += &text.replace(emit::NAME, &f);
                kernels.push('\n');
                f
            });
        }
        writeln!(calls, "    /* {} */", comment_safe(&k.label)).unwrap();
        calls += &call.replace(emit::NAME, called);
        match &k.body {
            KernelBody::Gemm(g) if !products.contains(&g.b.dtype) => products.push(g.b.dtype),
            // Stop before a state takes a value that was never computed.
            KernelBody::Loop(l) if emit::indexed(l) => {
                calls += "    if (*(int *)A_ != FRUGL_OK)\n        return 0;\n";
            }
            _ => {}
        }
    }
    let gemms: String = products.iter().map(|&d| gemm(d)).collect();

    let up = name.to_ascii_uppercase();
    let out = p.buffer(c.output);
    let (mut decls, mut defs) = (String::new(), String::new());
    let mut params = Vec::new();
    for &b in &p.inputs {
        let buf = p.buffer(b);
        let (ty, input) = (
            storage_ty(buf.dtype),
            c_ident(buf.name.trim_start_matches("batch.")),
        );
        if c.by_value {
            // `idx` and `pos` of a model that writes a token at a time.
            let input = if input == "idx" { "token" } else { "pos" };
            params.push(format!("{ty} {input}"));
            let store = format!("    *({ty} *)(A_ + {}) = {input};\n", at[b.index()]);
            calls.insert_str(0, &store);
            continue;
        }
        writeln!(
            decls,
            "/* Write the {} values of `batch.{input}` here before each call. */\nextern {ty} *const {name}_{input};\n",
            buf.elems
        )
        .unwrap();
        writeln!(
            defs,
            "{ty} *const {name}_{input} = ({ty} *)(A_ + {});",
            at[b.index()]
        )
        .unwrap();
    }
    if !c.chars.is_empty() {
        let n = c.chars.len();
        let numbers: Vec<String> = c.chars.iter().map(|&c| (c as u32).to_string()).collect();
        writeln!(
            decls,
            "/* The character of each token, its number in Unicode. */\nextern const uint32_t {name}_chars[{n}];\n"
        )
        .unwrap();
        let numbers = numbers.join(",");
        writeln!(defs, "const uint32_t {name}_chars[{n}] = {{{numbers}}};").unwrap();
    }
    if !defs.is_empty() {
        defs.push('\n');
    }
    let params = match params.is_empty() {
        true => "void".into(),
        false => params.join(", "),
    };
    let does = match (c.by_value, states) {
        (true, true) => {
            "Reads the token at position `pos`, counted from 0, and gives a score for\n   each token that may come next. The buffer keeps the text so far: position 0\n   starts a new one."
        }
        _ => "Gives the values that the model predicts.",
    };
    let header = format!(
        "/* {name}.h: generated by frugl. Do not edit. */\n\
         #ifndef {up}_H\n#define {up}_H\n\n#include <stdint.h>\n\n\
         #define {up}_RAM {ram} /* bytes of the static buffer */\n\
         #define {up}_WEIGHTS {} /* bytes of the weights in flash */\n\
         #define {up}_OUT {} /* values that {name}_predict() gives */\n\n\
         #ifdef __cplusplus\nextern \"C\" {{\n#endif\n\n\
         {decls}/* {does}\n   They stay until the next call. It gives 0 if a number is out of range. */\n\
         const float *{name}_predict({params});\n\n\
         #ifdef __cplusplus\n}}\n#endif\n\n#endif\n",
        flash.len(),
        out.elems,
    );
    let start = RUNTIME.find("/* Float to i32 with").expect("the helpers");
    let end = RUNTIME.find("/* End of the helpers").expect("their end");
    let mut source = format!(
        "/* {name}.c: generated by frugl. Do not edit.\n   {ram} bytes of RAM and {} bytes of weights in flash. It allocates nothing and\n   needs no library. */\n#include \"{name}.h\"\n",
        flash.len()
    );
    source += PRELUDE;
    source += &RUNTIME[start..end];
    if kernels.contains("frugl_sqrtf(") {
        source += SQRT;
    }
    source += &gemms;
    writeln!(
        source,
        "/* Every value of a call. It starts with the status. */\nstatic uint8_t A_[{ram}] FRUGL_ALIGNED;\n"
    )
    .unwrap();
    source += &defs;
    write!(
        source,
        "/* The weights. */\nstatic const uint8_t W_[{}] FRUGL_ALIGNED = {{",
        flash.len().max(1)
    )
    .unwrap();
    for (i, b) in flash.iter().enumerate() {
        if i % 24 == 0 {
            source.push_str("\n    ");
        }
        write!(source, "{b},").unwrap();
    }
    if flash.is_empty() {
        source.push('0');
    }
    source += "\n};\n\n";
    source += &kernels;
    writeln!(
        source,
        "const float *{name}_predict({params})\n{{\n    *(int *)A_ = FRUGL_OK;\n{calls}    return (const float *)(A_ + {});\n}}",
        at[c.output.index()]
    )
    .unwrap();
    ChipSource {
        files: [(format!("{name}.h"), header), (format!("{name}.c"), source)],
        ram,
        flash: flash.len() as u64,
    }
}

/// What the file has before the helpers of `frugl_rt.h`. The results have to
/// be those of the interpreter, so it turns off what a compiler may do to
/// them. Clang still changes them with `-ffp-contract=fast` or a part of
/// `-ffast-math`, which no chip's toolchain sets.
const PRELUDE: &str = r#"#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

/* The results are the same bits as on the computer that made this file, so a
 * product and a sum stay two operations. Do not give Clang the flag
 * -ffp-contract=fast. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off", "no-math-errno", "no-strict-aliasing")
#endif
#if defined(__FAST_MATH__)
#error "compile this file without -ffast-math, which changes the results"
#endif
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the weights are for a chip that is little-endian"
#endif

/* A kernel stays a function of its own. GCC 12.2, 13.1 to 13.3 and 14.1
 * wrongly found that one which widens bf16 values writes no memory, and
 * dropped its call. */
#if defined(__GNUC__) && !defined(__clang__)
#define FRUGL_KERNEL __attribute__((noipa)) static
#else
#define FRUGL_KERNEL static
#endif
#if defined(__GNUC__)
#define FRUGL_ALIGNED __attribute__((aligned(4)))
#else
#define FRUGL_ALIGNED
#endif
#define FRUGL_CHIP
#if defined(__GNUC__)
#define FRUGL_FN __attribute__((unused)) static inline
#else
#define FRUGL_FN static inline
#endif
enum { FRUGL_OK, FRUGL_ERR_INDEX };

"#;

/// The square root, which a processor either computes or has to call a
/// library for. Both ways round to nearest even.
const SQRT: &str = r#"/* sqrt(x), rounded to nearest even as the instruction of a processor does.
 * The root is found bit by bit, with one bit more than the result has. No
 * root lies halfway between two results. */
FRUGL_FN float frugl_sqrtf(float x)
{
#if defined(__thumb__) && defined(__ARM_FP)
    float y;
    __asm__("vsqrt.f32 %0, %1" : "=t"(y) : "t"(x));
    return y;
#else
    uint32_t m = frugl_bits(x) & 0x7FFFFF, r = 0, bit;
    int e = (int)(frugl_bits(x) >> 23);
    if (!(x > 0.0f) || e == 255)
        return x < 0.0f ? NAN : x;
    if (e > 0)
        m |= 0x800000;
    else
        for (e = 1; m < 0x800000; e--)
            m <<= 1;
    /* x is m * 2^(e - 150). An even power of 2 has a root. */
    e -= 127;
    if (e & 1) {
        m <<= 1;
        e--;
    }
    for (bit = 1u << 24; bit != 0; bit >>= 1)
        if ((uint64_t)(r | bit) * (r | bit) <= (uint64_t)m << 25)
            r |= bit;
    return frugl_float(((uint32_t)(e / 2 + 126) << 23) + ((r + 1) >> 1));
#endif
}

"#;

/// The GEMM whose B is stored in `d`, with the arguments of `frugl_sgemm`.
/// Each sum adds its products in order, as the portable GEMM does.
fn gemm(d: DType) -> String {
    let (b, before, value) = match d {
        DType::F32 => ("const float *b", "", "b[at]"),
        DType::BF16 => ("const uint16_t *b", "", "frugl_bf16_load(b[at])"),
        DType::F16 => ("const uint16_t *b", "", "frugl_f16_load(b[at])"),
        // A row of B starts a block, so the scale changes every 32 values.
        DType::Q8 => ("const uint8_t *b, const uint16_t *s", SCALE, "q8"),
        DType::Q4 => ("const uint8_t *b, const uint16_t *s", SCALE, "q4"),
        DType::Fp4 => ("const uint8_t *b, const uint16_t *s", SCALE, "fp4"),
        d => unreachable!("no GEMM reads {d}"),
    };
    let value = match value {
        "q8" => "(float)(int8_t)b[at] * scale",
        "q4" => {
            "(float)((at % 32 < 16 ? b[at / 32 * 16 + at % 16] & 15 : b[at / 32 * 16 + at % 16] >> 4) - 8) * scale"
        }
        "fp4" => {
            "(float)frugl_fp4_code(at % 32 < 16 ? b[at / 32 * 16 + at % 16] & 15 : b[at / 32 * 16 + at % 16] >> 4) * scale"
        }
        v => v,
    };
    format!(
        "/* C = alpha * op(A) * op(B) + beta * C, where op transposes with ta or tb.
 * op(A) is m by k and op(B) is k by n, stored in {d}. */
static void frugl_gemm_{d}(int ta, int tb, int m, int n, int k, float alpha, const float *a, int lda,
                          {b}, int ldb, float beta, float *c, int ldc)
{{
    const ptrdiff_t da = ta ? lda : 1, db = tb ? 1 : ldb;
    for (int i = 0; i < m; i++) {{
        for (int j = 0; j < n; j++) {{
            const float *x = a + (ta ? (ptrdiff_t)i : (ptrdiff_t)i * lda);
            ptrdiff_t at = tb ? (ptrdiff_t)j * ldb : (ptrdiff_t)j;
            float sum = beta == 0.0f ? 0.0f : beta * c[(ptrdiff_t)i * ldc + j];
{}            for (int p = 0; p < k; p++, x += da, at += db) {{
{before}                sum += alpha * *x * ({value});
            }}
            c[(ptrdiff_t)i * ldc + j] = sum;
        }}
    }}
}}

",
        if before.is_empty() { "" } else { "            float scale = 0.0f;\n" }
    )
}

const SCALE: &str = "                if (!tb || at % 32 == 0 || p == 0)
                    scale = frugl_bf16_load(s[at / 32]);
";
