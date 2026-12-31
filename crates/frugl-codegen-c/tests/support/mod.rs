//! Helpers shared by the tests that run generated models against the
//! interpreter: test inputs, the interpreter's reference values and the
//! driver's dumps.

use frugl_autodiff::{Optimizer, build_step, build_template_step};
use frugl_codegen_c::CC;
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Leaf, Op};
use frugl_sched::{KernelProgram, Target};
use std::ffi::OsStr;
use std::fmt::Write;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

mod tools;
#[allow(unused_imports)] // The tests of Vulkan need no tools.
pub use tools::*;

/// Waits for one of three slots. A test holds it while it builds and runs a
/// model, to keep the machine's load low.
pub fn slot() -> MutexGuard<'static, ()> {
    static SLOTS: [Mutex<()>; 3] = [const { Mutex::new(()) }; 3];
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed) % SLOTS.len();
    SLOTS[n].lock().unwrap_or_else(|e| e.into_inner())
}

/// xorshift64*, for test inputs.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [-1, 1), with 2^-20 resolution so values are exact in f32.
    pub fn uniform(&mut self) -> f64 {
        ((self.next() >> 44) as f64) / (1u64 << 19) as f64 - 1.0
    }

    pub fn below(&mut self, n: u64) -> f64 {
        (self.next() % n) as f64
    }
}

#[derive(Clone, Copy)]
pub struct Case {
    pub name: &'static str,
    pub src: &'static str,
    pub steps: usize,
    pub seed: u64,
    /// Exclusive upper bound of each i32 input's values.
    pub int_bounds: &'static [(&'static str, u64)],
    pub scalars: &'static [(&'static str, f64)],
}

/// One step's values of every input, as row-major f64.
pub type Feed = Vec<Vec<f64>>;

pub fn gen_feed(g: &Graph, case: &Case, rng: &mut Rng) -> Feed {
    g.inputs
        .iter()
        .map(|inp| {
            (0..inp.ty.elems())
                .map(|_| match inp.ty.dtype {
                    DType::F32 => rng.uniform(),
                    DType::I32 => {
                        let (_, n) = case
                            .int_bounds
                            .iter()
                            .find(|(name, _)| *name == inp.name)
                            .unwrap_or_else(|| panic!("no bound for i32 input `{}`", inp.name));
                        rng.below(*n)
                    }
                    DType::Bool => rng.below(2),
                    d => panic!("unsupported input dtype {d}"),
                })
                .collect()
        })
        .collect()
}

pub fn push_values(out: &mut Vec<u8>, dtype: DType, vals: &[f64]) {
    for &v in vals {
        match dtype {
            DType::F32 => out.extend((v as f32).to_ne_bytes()),
            DType::I32 => out.extend((v as i32).to_ne_bytes()),
            DType::Bool => out.push((v != 0.0) as u8),
            DType::BF16 => out.extend(frugl_interp::to_bf16(v as f32).to_ne_bytes()),
            DType::F16 => out.extend(frugl_interp::to_f16(v as f32).to_ne_bytes()),
            d => panic!("unsupported dtype {d}"),
        }
    }
}

/// Reads `elems` values of `dtype` from `bytes` at `*pos`.
pub fn read_values(bytes: &[u8], pos: &mut usize, dtype: DType, elems: usize) -> Vec<f64> {
    if dtype.is_quantized() {
        let n = dtype.bytes(elems) as usize;
        let v = frugl_interp::dequantize(dtype, &bytes[*pos..*pos + n], elems);
        *pos += n;
        return v.into_iter().map(|x| x as f64).collect();
    }
    let size = dtype.size();
    let chunk = &bytes[*pos..*pos + elems * size];
    *pos += elems * size;
    chunk
        .chunks(size)
        .map(|c| match dtype {
            DType::F32 => f32::from_ne_bytes(c.try_into().unwrap()) as f64,
            DType::I32 => i32::from_ne_bytes(c.try_into().unwrap()) as f64,
            DType::BF16 => {
                let bits = u16::from_ne_bytes(c.try_into().unwrap());
                f32::from_bits((bits as u32) << 16) as f64
            }
            DType::F16 => f16_value(u16::from_ne_bytes(c.try_into().unwrap())),
            DType::I8 => c[0] as i8 as f64,
            DType::Bool => c[0] as f64,
            d => panic!("unsupported dtype {d}"),
        })
        .collect()
}

/// The value of the f16 with the bits `h`.
fn f16_value(h: u16) -> f64 {
    let (e, m) = ((h >> 10) & 0x1F, (h & 0x3FF) as f64);
    let v = match e {
        0 => m * 2f64.powi(-24),
        0x1F if m == 0.0 => f64::INFINITY,
        0x1F => f64::NAN,
        e => (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15),
    };
    if h >> 15 == 1 { -v } else { v }
}

/// Relative error of `c` against the reference `r`. Infinities and NaNs must
/// match exactly.
pub fn rel_err(c: f64, r: f64) -> f64 {
    if c == r || (c.is_nan() && r.is_nan()) {
        0.0
    } else if !c.is_finite() || !r.is_finite() {
        f64::INFINITY
    } else {
        (c - r).abs() / r.abs().max(f64::MIN_POSITIVE)
    }
}

/// The interpreter's values, in the order the C driver dumps them: initial
/// persistent tensors, then per step all outputs and persistent tensors.
pub fn reference(g: &Graph, case: &Case, feeds: &[Feed]) -> Vec<(String, Vec<f64>)> {
    let mut env = Env::<f32>::new(g, case.seed);
    let persistent = |env: &Env<f32>, step: usize, out: &mut Vec<(String, Vec<f64>)>| {
        let roots = g
            .params
            .iter()
            .enumerate()
            .filter(|(i, _)| env.params[*i].is_some())
            .map(|(i, p)| (Leaf::Param(i as u32), &p.name));
        let states = g
            .states
            .iter()
            .enumerate()
            .map(|(i, s)| (Leaf::State(i as u32), &s.name));
        for (leaf, name) in roots.chain(states) {
            let t = env.get(g, leaf).unwrap();
            out.push((format!("step {step} {name}"), t.to_f64()));
        }
    };
    let mut out = Vec::new();
    persistent(&env, 0, &mut out);
    for (step, feed) in feeds.iter().enumerate() {
        for (inp, vals) in g.inputs.iter().zip(feed) {
            env.set(g, &inp.name, Tensor::from_f64(inp.ty.shape.clone(), vals))
                .unwrap();
        }
        for (name, v) in case.scalars {
            env.set(g, name, Tensor::from_f64([], &[*v])).unwrap();
        }
        let outs = eval_graph(g, &mut env).unwrap();
        for (o, t) in g.outputs.iter().zip(outs) {
            out.push((format!("step {} output {}", step + 1, o.name), t.to_f64()));
        }
        persistent(&env, step + 1, &mut out);
    }
    out
}

/// The C driver's dump, split by the same tensors as [`reference`].
pub fn parse_dump(p: &KernelProgram, bytes: &[u8], steps: usize) -> Vec<Vec<f64>> {
    let mut pos = 0;
    let mut out = Vec::new();
    let mut read = |b: frugl_sched::BufferId, out: &mut Vec<Vec<f64>>| {
        let buf = p.buffer(b);
        out.push(read_values(bytes, &mut pos, buf.dtype, buf.elems));
    };
    for &b in &p.persistent {
        read(b, &mut out);
    }
    for _ in 0..steps {
        for (_, b) in &p.outputs {
            read(*b, &mut out);
        }
        for &b in &p.persistent {
            read(b, &mut out);
        }
    }
    assert_eq!(pos, bytes.len(), "dump has trailing bytes");
    out
}

pub fn run(cmd: &mut Command) {
    let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(
        out.status.success(),
        "{cmd:?} failed with {}\n{}{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The options of the model `name` with a driver.
#[allow(dead_code)] // Not every test program needs a driver.
pub fn options(name: &str) -> frugl_codegen_c::Options {
    frugl_codegen_c::Options {
        emit_main: true,
        ..frugl_codegen_c::Options::named(name)
    }
}

/// Compiles each of the C `sources` in `dir` with `flags` and links them into
/// the program `exe` with the flags `link`. Each source has its own `cc -c`
/// because ccache keeps nothing of a run that also links.
#[allow(dead_code)] // The Metal tests also compile Objective-C and do not use it.
pub fn build_c<S: AsRef<OsStr>>(
    dir: &Path,
    flags: &[S],
    sources: &[impl AsRef<str>],
    exe: &str,
    link: &[S],
) {
    let cc = || {
        let mut cc = Command::new(CC);
        cc.current_dir(dir);
        cc
    };
    let object = |source: &str| format!("{source}.o");
    for source in sources.iter().map(AsRef::as_ref) {
        run(cc().args(flags).args(["-c", source, "-o", &object(source)]));
    }
    run(cc()
        .args(sources.iter().map(|s| object(s.as_ref())))
        .args(["-o", exe])
        .args(link));
}

/// `steps` driver `--feed` records of random inputs, with every i32 input
/// below `int_bound`, and the values of `scalars`.
pub fn random_feed(g: &Graph, steps: usize, int_bound: u64, scalars: &[(&str, f64)]) -> Vec<u8> {
    let mut rng = Rng(0x5EED_0000 ^ steps as u64);
    let mut feed = Vec::new();
    for _ in 0..steps {
        for inp in &g.inputs {
            let vals: Vec<f64> = (0..inp.ty.elems())
                .map(|_| match inp.ty.dtype {
                    DType::F32 => rng.uniform(),
                    DType::I32 => rng.below(int_bound),
                    DType::Bool => rng.below(2),
                    d => panic!("unsupported input dtype {d}"),
                })
                .collect();
            push_values(&mut feed, inp.ty.dtype, &vals);
        }
        for s in &g.scalars {
            let v = scalars.iter().find(|(n, _)| *n == s.name).unwrap().1;
            push_values(&mut feed, DType::F32, &[v]);
        }
    }
    feed
}

/// The driver's `--feed` records for `feeds`, with the case's scalars.
pub fn feed_bytes(g: &Graph, case: &Case, feeds: &[Feed]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in feeds {
        for (inp, vals) in g.inputs.iter().zip(f) {
            push_values(&mut out, inp.ty.dtype, vals);
        }
        for s in &g.scalars {
            let v = case.scalars.iter().find(|(n, _)| *n == s.name).unwrap().1;
            push_values(&mut out, DType::F32, &[v]);
        }
    }
    out
}

/// Largest error per element and relative to each tensor's largest value.
#[derive(Copy, Clone, Default)]
pub struct Errors {
    pub elem: f64,
    pub norm: f64,
}

/// The largest errors of `got` against the reference `expect`. `check` sees
/// each value's name, index, value, reference value and errors.
pub fn errors(
    got: &[Vec<f64>],
    expect: &[(String, Vec<f64>)],
    mut check: impl FnMut(&str, usize, f64, f64, Errors),
) -> Errors {
    assert_eq!(got.len(), expect.len());
    let mut max = Errors::default();
    for (c, (what, r)) in got.iter().zip(expect) {
        assert_eq!(c.len(), r.len(), "{what}: length");
        let scale = r
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0f64, |m, v| m.max(v.abs()));
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let elem = rel_err(cv, rv);
            let norm = if elem == 0.0 || !rv.is_finite() {
                elem
            } else {
                (cv - rv).abs() / scale.max(rv.abs()).max(f64::MIN_POSITIVE)
            };
            check(what, i, cv, rv, Errors { elem, norm });
            max.elem = max.elem.max(elem);
            max.norm = max.norm.max(norm);
        }
    }
    max
}

/// A training step with several losses, two of them of the same logits.
pub fn losses_step() -> Graph {
    let fwd = frugl_ir::text::parse(include_str!("../graphs/losses.fgir")).unwrap();
    build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph
}

/// The training step of a SwiGLU layer as it is, with its updates moved up,
/// and as planned for `target` without a budget, which keeps fewer values.
#[allow(dead_code)] // Not every backend's tests run it.
pub fn swiglu_steps(target: Target) -> [Graph; 2] {
    let fwd = frugl_ir::text::parse(include_str!("../graphs/swiglu.fgir")).unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    let marks = frugl_plan::inline(&g, target);
    assert!(marks.iter().filter(|&&m| m).count() >= 3);
    [&[], &marks[..]].map(|m| frugl_plan::rewrite(&g, m, target))
}

/// The training step of examples/tiny and its number of classes.
pub fn tiny_step() -> (Graph, u64) {
    let m = frugl_front::compile(include_str!("../../../../examples/tiny/tiny.frugl")).unwrap();
    let step = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let classes = step
        .graph
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::SoftmaxXent { classes } => Some(classes as u64),
            _ => None,
        })
        .unwrap();
    (step.graph, classes)
}

/// A graph that stores f32 inputs to bf16, f16 and i8 and loads them back,
/// also through a transposed bf16 view, and its input: ties, values just
/// past a tie, the largest finite values, infinities, NaN, signed zeros and
/// subnormals of f32, bf16 and f16, then random bit patterns.
pub fn round_trip() -> (String, Vec<u32>) {
    const N: usize = 4096;
    let src = format!(
        "input x: f32[{N}]\n\
         %x = input(x) : f32[{N}]\n\
         %b = cast(%x) : bf16[{N}]\n\
         %y = cast(%b) : f32[{N}]\n\
         %b2 = reshape(%b) : bf16[64,64]\n\
         %bt = permute(%b2, perm=[1,0]) : bf16[64,64]\n\
         %yt = cast(%bt) : f32[64,64]\n\
         %h = cast(%x) : f16[{N}]\n\
         %z = cast(%h) : f32[{N}]\n\
         %c = cast(%x) : i8[{N}]\n\
         %i = cast(%c) : f32[{N}]\n\
         output y = %y\n\
         output yt = %yt\n\
         output z = %z\n\
         output i = %i\n"
    );
    let bits: Vec<u32> = vec![
        0x0000_0000, // 0
        0x8000_0000, // -0
        0x3F80_0000, // 1
        0x3F80_8000, // 1 + 2^-8, a bf16 tie that rounds down to even
        0x3F81_8000, // 1 + 3 * 2^-8, a bf16 tie that rounds up to even
        0x3F80_8001, // just past a bf16 tie
        0x3F7F_FFFF, // just below 1
        0x3F80_1000, // 1 + 2^-11, an f16 tie that rounds down to even
        0x3F80_3000, // 1 + 3 * 2^-11, an f16 tie that rounds up to even
        0x7F7F_FFFF, // largest f32, bf16 infinity
        0xFF7F_FFFF,
        0x7F7F_7FFF, // largest f32 that rounds to a finite bf16
        0x7F80_0000, // infinity
        0xFF80_0000,
        0x7FC0_0000, // quiet NaN
        0xFFC0_0001,
        0x7F80_0001, // signalling NaN
        0x0000_0001, // smallest f32 subnormal
        0x0000_8000, // an f32 subnormal on a bf16 tie, rounds down
        0x0001_8000, // an f32 subnormal on a bf16 tie, rounds up
        0x007F_FFFF, // largest f32 subnormal, rounds up to a normal bf16
        0x8000_8001,
        0x477F_E000, // 65504, the largest f16
        0x477F_EFFF, // just below 65520
        0x477F_F000, // 65520, f16 infinity
        0x3880_0000, // 2^-14, the smallest normal f16
        0x387F_F000, // just below 2^-14, rounds up to it
        0x3380_0000, // 2^-24, the smallest f16 subnormal
        0x3300_0000, // 2^-25, an f16 tie that rounds to 0
        0x3300_0001, // just past it
        0x3340_0000, // 0.75 * 2^-24, rounds up to 2^-24
        0x33C0_0000, // 1.5 * 2^-24, a tie that rounds up to 2^-23
        0x3420_0000, // 2.5 * 2^-24, a tie that rounds down to 2^-23
        0x3500_0000, // 2^-21, a multiple of 2^-24
        0x3501_0000, // between two f16 subnormals
        0xC02C_CCCD, // -2.7
        0x42FE_0000, // 127
        0x4300_0000, // 128, past the largest i8
        0xC300_0000, // -128, the smallest i8
        0xC301_0000, // -129
    ];
    // Eight of each in a row, so that every lane of a vector loop gets it.
    // The upper lanes can round with other instructions than the lower ones.
    let mut bits: Vec<u32> = bits.into_iter().flat_map(|b| [b; 8]).collect();
    let mut rng = Rng(0xB16);
    while bits.len() < N {
        bits.push(rng.next() as u32);
    }
    (src, bits)
}

/// A graph of elementwise `max` and `min` over every pair of NaN, signed
/// zeros, infinities and 1 and -1, of inputs `a` and `b`, and of
/// `reduce_max` over rows of signed zeros and NaN in `z`, with the values
/// of its inputs. The rows have 9 values, so that a GPU splits each among
/// the threads of a block.
pub fn max_min_pairs() -> (String, Vec<Vec<f64>>) {
    let v = [
        f64::NAN,
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let n = v.len() * v.len();
    let src = format!(
        "input a: f32[{n}]\n\
         input b: f32[{n}]\n\
         input z: f32[4,9]\n\
         %a = input(a) : f32[{n}]\n\
         %b = input(b) : f32[{n}]\n\
         %z = input(z) : f32[4,9]\n\
         %mx = max(%a, %b) : f32[{n}]\n\
         %mn = min(%a, %b) : f32[{n}]\n\
         %rz = reduce_max(%z, axes=[1]) : f32[4]\n\
         output mx = %mx\n\
         output mn = %mn\n\
         output rz = %rz\n"
    );
    let a = v.iter().flat_map(|&x| [x; 7]).collect();
    let b = v.iter().flat_map(|_| v).collect();
    let (p, m, nan) = (0.0, -0.0, f64::NAN);
    let rows = [[m, p, m], [p, m, m], [m, m, m], [nan, m, nan]];
    let z = rows
        .iter()
        .flat_map(|r| r.iter().copied().chain([m; 6]))
        .collect();
    (src, vec![a, b, z])
}

/// The flags that `frugl train` adds for a step on this machine's CPU.
#[allow(dead_code)] // The GPU tests do not use it.
pub fn step_flags() -> Vec<&'static str> {
    let mut flags = vec!["-ffp-contract=off"];
    if cfg!(target_arch = "x86_64") {
        flags.push("-march=native");
    }
    flags.extend(frugl_codegen_c::LOOP_FLAGS);
    if frugl_codegen_c::cc_is_gcc() {
        flags.extend(frugl_codegen_c::GCC_LOOP_FLAGS);
    }
    flags.push(frugl_codegen_c::CHUNK_FLAG);
    flags
}

/// A graph of matmuls of every `m` in `ms`, `k` in `ks` and `n` in `ns`, with
/// B a param of dtype `d` as stored and, unless it is quantized,
/// transposed. A quantized B has rows of whole blocks, so it takes the
/// next `n` that allows.
#[allow(dead_code)] // The tests of C do not use it.
pub fn products(d: DType, ms: &[usize], ks: &[usize], ns: &[usize]) -> String {
    let quant = d.is_quantized();
    let (mut leaves, mut nodes, mut outs) = (String::new(), String::new(), String::new());
    for &k in ks {
        for &m in ms {
            writeln!(leaves, "input x{m}_{k}: f32[{m},{k}]").unwrap();
            writeln!(nodes, "%x{m}_{k} = input(x{m}_{k}) : f32[{m},{k}]").unwrap();
        }
        for &n in ns {
            let n = if quant {
                n.next_multiple_of(d.block())
            } else {
                n
            };
            for t in if quant { &["", "t"][..1] } else { &["", "t"] } {
                let w = format!("w{t}{k}_{n}");
                let (r, c) = stored(k, n, *t == "t");
                writeln!(leaves, "param {w}: {d}[{r},{c}] = normal(1.0)").unwrap();
                writeln!(nodes, "%{w} = param({w}) : {d}[{r},{c}]").unwrap();
                let b = if d == DType::F32 {
                    w.clone()
                } else {
                    writeln!(nodes, "%{w}f = cast(%{w}) : f32[{r},{c}]").unwrap();
                    format!("{w}f")
                };
                let flag = if *t == "t" { ", tb" } else { "" };
                for &m in ms {
                    let o = format!("o{t}{m}_{k}_{n}");
                    writeln!(nodes, "%{o} = matmul(%x{m}_{k}, %{b}{flag}) : f32[{m},{n}]").unwrap();
                    writeln!(outs, "output {o} = %{o}").unwrap();
                }
            }
        }
    }
    format!("{leaves}\n{nodes}\n{outs}")
}

/// Rows and columns of an operand as stored.
#[allow(dead_code)] // As above.
pub fn stored(rows: usize, cols: usize, t: bool) -> (usize, usize) {
    if t { (cols, rows) } else { (rows, cols) }
}
