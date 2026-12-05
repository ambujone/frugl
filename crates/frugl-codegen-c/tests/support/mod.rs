//! Helpers shared by the tests that run generated models against the
//! interpreter: test inputs, the interpreter's reference values and the
//! driver's dumps.

use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Leaf};
use frugl_sched::KernelProgram;
use std::process::Command;

pub fn have_cc() -> bool {
    Command::new("cc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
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
            d => panic!("unsupported dtype {d}"),
        }
    }
}

/// Reads `elems` values of `dtype` from `bytes` at `*pos`.
pub fn read_values(bytes: &[u8], pos: &mut usize, dtype: DType, elems: usize) -> Vec<f64> {
    let size = dtype.size();
    let chunk = &bytes[*pos..*pos + elems * size];
    *pos += elems * size;
    chunk
        .chunks(size)
        .map(|c| match dtype {
            DType::F32 => f32::from_ne_bytes(c.try_into().unwrap()) as f64,
            DType::I32 => i32::from_ne_bytes(c.try_into().unwrap()) as f64,
            DType::Bool => c[0] as f64,
            d => panic!("unsupported dtype {d}"),
        })
        .collect()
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
        "{cmd:?} failed\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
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
