//! A differential test against PyTorch: every op with a backward rule, at
//! random shapes and values.
//!
//! For each seed [`generate`] writes a small graph around one op and picks
//! its inputs. frugl and PyTorch compute in f64:
//!
//! - the output `y`,
//! - the vector-Jacobian product of `y` with a random cotangent `dy`,
//! - the product of the Hessian of `sum(dy * y)` with a random vector, for
//!   the inputs and for `dy`: the gradient of the gradients.
//!
//! All have to agree to 1e-9 of the value, or to 1e-12 of the largest value
//! next to it (at least 1) where terms cancel. `against_stored_values` compares fixed seeds
//! with `torch_golden.txt`, which PyTorch 2.16.0 computed, so it needs no
//! Python. For new seeds and larger shapes install PyTorch and run
//!
//! ```sh
//! FRUGL_TORCH_SECONDS=600 cargo test --release -p frugl-autodiff \
//!     --test torch -- --ignored --nocapture
//! ```
//!
//! It prints the graph and the inputs of the first few cases that differ.
//! `FRUGL_TORCH_SEED` sets the first seed and `FRUGL_TORCH_COUNT=1` with it
//! runs one seed of every op again. After a change of the cases,
//! `FRUGL_BLESS=1` computes the stored values again.
//!
//! At a tie `max` and `min` give half of the gradient to each operand and a
//! reduction to the maximum shares it evenly, as in PyTorch. The elementwise
//! ops also meet zeros, NaN and infinities. Three infinite slopes differ from
//! PyTorch's: the one of `sqrt` at 0, which frugl takes as 0, the one of
//! `rsqrt` at -0, whose sign frugl takes from the zero,
//! and the second derivative of a division by 0, where PyTorch adds two
//! infinities to NaN. A reduction with a NaN has no cases: frugl leaves
//! the NaN out and `amax` returns it.

use frugl_autodiff::{hvp, vjp};
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::{BinaryOp, Graph, Leaf, NodeId, Op, ReduceOp, UnaryOp, text};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const GOLDEN: &str = include_str!("torch_golden.txt");

/// Cases of each kind with stored values.
const STORED: u64 = 10;

/// What a case is made around: an op by its name, or a few ops together that
/// frugl differentiates in another way or that meet special values.
#[rustfmt::skip]
const KINDS: [&str; 44] = [
    "neg", "abs", "exp", "log", "sqrt", "rsqrt", "recip", "tanh", "sin", "cos",
    "add", "sub", "mul", "div", "max", "min", "pow", "constant power", "where", "cast",
    "reshape", "permute", "broadcast", "slice", "pad", "concat", "reduce_sum", "reduce_max",
    "matmul", "decay_mul", "decay_solve", "gather", "scatter_add", "softmax", "softmax_bwd",
    "causal_mask", "softmax_xent", "softmax_xent_bwd", "dropout", "tied table", "attention",
    "conv2d", "conv2d_input_bwd", "conv2d_weight_bwd",
];

/// SplitMix64, for reproducible cases.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next() >> 11) as f64 / (1u64 << 53) as f64)
    }

    /// Uniform in `0..n`.
    fn pick(&mut self, n: usize) -> usize {
        ((self.next() >> 32) as usize) % n
    }

    /// True once in `n` times.
    fn one_in(&mut self, n: usize) -> bool {
        self.pick(n) == 0
    }

    fn of<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.pick(xs.len())]
    }
}

/// The values an input may take.
#[derive(Copy, Clone)]
enum Values {
    /// Any number of the range.
    Within(f64, f64),
    /// Multiples of a half in the range, which are often equal.
    Round(f64, f64),
    /// An index below the size.
    Index(usize),
    /// Any number of the range, and now and then -inf.
    Logits(f64, f64),
    /// Any number of the range, and now and then NaN or an infinity.
    Gaps(f64, f64),
}

struct Case {
    kind: &'static str,
    seed: u64,
    /// The graph, with the output `y`.
    graph: String,
    /// The values of its inputs, of `dy` and of the vector.
    values: Vec<(String, Vec<f64>)>,
}

struct Gen {
    rng: Rng,
    /// The largest size of a dim.
    most: usize,
    inputs: Vec<(String, Vec<usize>, Values)>,
    body: String,
}

fn list(xs: &[usize]) -> String {
    let xs: Vec<String> = xs.iter().map(usize::to_string).collect();
    format!("[{}]", xs.join(","))
}

fn elems(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl Gen {
    fn dim(&mut self) -> usize {
        1 + self.rng.pick(self.most)
    }

    /// `lo..=hi` dims, of at most `most^2` elements in all.
    fn shape(&mut self, lo: usize, hi: usize) -> Vec<usize> {
        let rank = lo + self.rng.pick(hi - lo + 1);
        let mut left = self.most.pow(2);
        let mut dims = Vec::new();
        for _ in 0..rank {
            let d = self.dim().min(left);
            left /= d;
            dims.push(d);
        }
        dims
    }

    fn input(&mut self, name: &str, shape: &[usize], values: Values) {
        self.inputs.push((name.into(), shape.to_vec(), values));
    }

    /// A node of an f32 type.
    fn node(&mut self, name: &str, op: &str, args: &str, shape: &[usize]) {
        self.typed(name, op, args, "f32", shape);
    }

    fn typed(&mut self, name: &str, op: &str, args: &str, dtype: &str, shape: &[usize]) {
        let shape = list(shape);
        writeln!(self.body, "%{name} = {op}({args}) : {dtype}{shape}").unwrap();
    }

    /// Values of one input: spread over the range, at round numbers, where
    /// ties and zeros are, or of very different sizes.
    fn values(&mut self, n: usize, v: Values) -> Vec<f64> {
        let (lo, hi) = match v {
            Values::Index(m) => return (0..n).map(|_| self.rng.pick(m) as f64).collect(),
            Values::Within(lo, hi)
            | Values::Round(lo, hi)
            | Values::Logits(lo, hi)
            | Values::Gaps(lo, hi) => (lo, hi),
        };
        let style = match v {
            Values::Round(..) => 0,
            _ => self.rng.pick(4),
        };
        let mut one = || {
            let x = self.rng.uniform(lo, hi);
            let x = match style {
                0 => (x * 2.0).round() / 2.0,
                1 => x * self.rng.of(&[1.0, 0.1, 0.01, 1e-3, 1e-4]),
                _ => x,
            };
            let special = matches!(v, Values::Logits(..) | Values::Gaps(..)) && self.rng.one_in(8);
            match v {
                Values::Logits(..) if special => f64::NEG_INFINITY,
                Values::Gaps(..) if special => {
                    self.rng.of(&[f64::NAN, f64::INFINITY, -f64::INFINITY])
                }
                _ => x.max(lo),
            }
        };
        (0..n).map(|_| one()).collect()
    }

    /// Writes the nodes of `kind` and declares their inputs.
    fn write(&mut self, kind: &'static str) {
        use Values::*;
        let any = Within(-2.0, 2.0);
        match kind {
            "neg" | "abs" | "sin" | "cos" | "tanh" | "exp" | "log" | "sqrt" | "rsqrt" | "recip" => {
                let s = self.shape(0, 4);
                let range = match kind {
                    "sqrt" | "log" | "rsqrt" => Gaps(-0.5, 4.0),
                    _ => Gaps(-6.0, 6.0),
                };
                self.input("x", &s, range);
                self.node("y", kind, "%x", &s);
            }
            "add" | "sub" | "mul" | "div" | "max" | "min" | "pow" => {
                let s = self.shape(0, 4);
                let (x, z) = match kind {
                    "pow" => (Gaps(-2.0, 3.0), Gaps(-3.0, 3.0)),
                    _ => (Gaps(-2.0, 2.0), Gaps(-2.0, 2.0)),
                };
                self.input("a", &s, x);
                // Both args can be one node, whose gradient is then a sum.
                if kind != "div" && self.rng.one_in(5) {
                    self.node("y", kind, "%a, %a", &s);
                } else if matches!(kind, "max" | "min") && self.rng.one_in(3) {
                    // `max(x, 0.0)`: a tie gives half to `x` and the rest to no one.
                    let c = self.rng.of(&["0.0", "0.5", "-1.0"]);
                    self.node("c", "const", c, &s);
                    let args = self.rng.of(&["%a, %c", "%c, %a"]);
                    self.node("y", kind, args, &s);
                } else {
                    self.input("b", &s, z);
                    self.node("y", kind, "%a, %b", &s);
                }
            }
            "constant power" => {
                let s = self.shape(0, 4);
                let p = self
                    .rng
                    .of(&[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 2.5]);
                self.input("x", &s, Gaps(-2.0, 2.0));
                self.node("p", "const", &format!("{p:?}"), &s);
                self.node("y", "pow", "%x, %p", &s);
            }
            "where" => {
                let s = self.shape(0, 4);
                self.input("a", &s, Gaps(-2.0, 2.0));
                self.input("b", &s, Gaps(-2.0, 2.0));
                self.typed("c", "lt", "%a, %b", "bool", &s);
                self.node("y", "where", "%c, %a, %b", &s);
            }
            "cast" => {
                let s = self.shape(0, 4);
                self.input("x", &s, Gaps(-2.0, 2.0));
                let to = self.rng.of(&["bf16", "f16"]);
                self.typed("c", "cast", "%x", to, &s);
                self.node("y", "cast", "%c", &s);
            }
            "reshape" => {
                let s = self.shape(0, 4);
                self.input("x", &s, any);
                // Move factors of the dims into new ones.
                let mut to = Vec::new();
                for d in s {
                    let cut = (1..=d).rev().find(|c| d % c == 0 && self.rng.one_in(2));
                    let cut = cut.unwrap_or(1);
                    match to.last_mut() {
                        Some(last) if self.rng.one_in(2) => *last *= cut,
                        _ => to.push(cut),
                    }
                    to.push(d / cut);
                }
                self.node("y", "reshape", "%x", &to);
            }
            "permute" => {
                let s = self.shape(1, 4);
                let mut perm: Vec<usize> = (0..s.len()).collect();
                for k in (1..s.len()).rev() {
                    perm.swap(k, self.rng.pick(k + 1));
                }
                self.input("x", &s, any);
                let to: Vec<usize> = perm.iter().map(|&p| s[p]).collect();
                self.node("y", "permute", &format!("%x, perm={}", list(&perm)), &to);
            }
            "broadcast" => {
                let to = self.shape(0, 4);
                let from = to[self.rng.pick(to.len() + 1)..].iter();
                let from: Vec<usize> = from.map(|&d| self.rng.of(&[1, d])).collect();
                self.input("x", &from, any);
                self.node("y", "broadcast", "%x", &to);
            }
            "slice" | "pad" => {
                let s = self.shape(1, 4);
                let start: Vec<usize> = s.iter().map(|&d| self.rng.pick(d)).collect();
                let part = |(&d, &a): (&usize, &usize)| a + 1 + self.rng.pick(d - a);
                let end: Vec<usize> = s.iter().zip(&start).map(part).collect();
                let part: Vec<usize> = start.iter().zip(&end).map(|(a, b)| b - a).collect();
                let (start, end) = (list(&start), list(&end));
                if kind == "slice" {
                    self.input("x", &s, any);
                    self.node("y", kind, &format!("%x, start={start}, end={end}"), &part);
                } else {
                    self.input("x", &part, any);
                    self.node("y", kind, &format!("%x, start={start}"), &s);
                }
            }
            "concat" => {
                let mut s = self.shape(1, 3);
                let axis = self.rng.pick(s.len());
                let mut total = 0;
                let mut args = Vec::new();
                for name in ["a", "b", "c"].into_iter().take(2 + self.rng.pick(2)) {
                    s[axis] = self.dim();
                    self.input(name, &s, any);
                    // An arg can appear twice.
                    for _ in 0..1 + self.rng.pick(5) / 4 {
                        total += s[axis];
                        args.push(format!("%{name}"));
                    }
                }
                s[axis] = total;
                self.node("y", kind, &format!("{}, axis={axis}", args.join(", ")), &s);
            }
            "reduce_sum" | "reduce_max" => {
                let s = self.shape(1, 4);
                let one = self.rng.pick(s.len());
                let axes = (0..s.len()).filter(|&k| k == one || self.rng.one_in(2));
                let axes: Vec<usize> = axes.collect();
                let keep = self.rng.one_in(2);
                let mut to = s.clone();
                axes.iter().for_each(|&k| to[k] = 1);
                if !keep {
                    to = (0..s.len())
                        .filter(|k| !axes.contains(k))
                        .map(|k| s[k])
                        .collect();
                }
                let range = self.rng.of(&[any, Round(-0.5, 0.5), Logits(-2.0, 2.0)]);
                self.input("x", &s, range);
                let keep = if keep { ", keep" } else { "" };
                self.node("y", kind, &format!("%x, axes={}{keep}", list(&axes)), &to);
            }
            "matmul" => {
                let batch = self.shape(0, 2);
                let (m, k, n) = (self.dim(), self.dim(), self.dim());
                let (ta, tb) = (self.rng.one_in(2), self.rng.one_in(2));
                // An operand without the batch dims is shared.
                let shared = self.rng.pick(4);
                let side = |own: bool, t: bool, r: usize, c: usize| {
                    let batch = if own { &batch[..] } else { &[] };
                    [batch, &if t { [c, r] } else { [r, c] }].concat()
                };
                let a = side(shared != 0, ta, m, k);
                let b = side(shared != 1, tb, k, n);
                self.input("a", &a, any);
                let flags = [ta.then_some(", ta"), tb.then_some(", tb")];
                let flags: String = flags.into_iter().flatten().collect();
                if a == b && self.rng.one_in(2) {
                    self.node(
                        "y",
                        kind,
                        &format!("%a, %a{flags}"),
                        &[&batch[..], &[m, n]].concat(),
                    );
                } else {
                    self.input("b", &b, any);
                    self.node(
                        "y",
                        kind,
                        &format!("%a, %b{flags}"),
                        &[&batch[..], &[m, n]].concat(),
                    );
                }
            }
            "decay_mul" | "decay_solve" => {
                let batch = self.shape(0, 2);
                let (t, k, v) = (self.dim() + self.rng.pick(3), self.dim(), self.dim());
                let of = |last: &[usize]| [&batch[..], &[t], last].concat();
                self.input("a", &of(&[k]), any);
                // The keys of the delta rule are in both scans.
                let twice = self.rng.one_in(4);
                if !twice {
                    self.input("b", &of(&[k]), any);
                }
                self.input("x", &of(&[v]), any);
                self.input("g", &of(&[]), Within(-3.0, 0.0));
                let b = if twice { "a" } else { "b" };
                let flag = self.rng.of(&["", ", reverse"]);
                self.node("y", kind, &format!("%a, %{b}, %x, %g{flag}"), &of(&[v]));
            }
            "gather" | "scatter_add" => {
                let table = self.shape(1, 3);
                let axis = self.rng.pick(table.len());
                let idx = self.shape(0, 2);
                let rows = [&table[..axis], &idx, &table[axis + 1..]].concat();
                self.input("i", &idx, Index(table[axis]));
                if kind == "gather" {
                    self.input("t", &table, any);
                    self.node("y", kind, &format!("%t, %i, axis={axis}"), &rows);
                } else {
                    self.input("s", &rows, any);
                    let acc = self.rng.one_in(2);
                    if acc {
                        self.input("acc", &table, any);
                    }
                    let acc = if acc { ", %acc" } else { "" };
                    self.node("y", kind, &format!("%s, %i{acc}, axis={axis}"), &table);
                }
            }
            "softmax" => {
                let s = self.shape(1, 4);
                let range = self.rng.of(&[any, Within(-900.0, 900.0)]);
                self.input("x", &s, range);
                self.node("y", kind, "%x", &s);
            }
            "softmax_bwd" => {
                let s = self.shape(1, 4);
                self.input("p", &s, any);
                self.input("d", &s, any);
                self.node("y", kind, "%p, %d", &s);
            }
            "causal_mask" | "attention" => {
                let t = 1 + self.dim();
                let s = [&self.shape(0, 2)[..], &[t, t]].concat();
                self.input("x", &s, any);
                let window = match self.rng.one_in(2) {
                    true => format!(", window={}", 1 + self.rng.pick(t - 1)),
                    false => String::new(),
                };
                if kind == "attention" {
                    self.node("m", "causal_mask", &format!("%x, fill=-inf{window}"), &s);
                    self.node("y", "softmax", "%m", &s);
                } else {
                    let fill = self.rng.of(&["0.0", "-inf", "1.5"]);
                    self.node("y", kind, &format!("%x, fill={fill}{window}"), &s);
                }
            }
            "softmax_xent" | "softmax_xent_bwd" => {
                let n = self.shape(0, 2);
                let v = self.dim() + self.rng.pick(2);
                let classes = 1 + self.rng.pick(v);
                let x = [&n[..], &[v]].concat();
                let range = [any, Within(-900.0, 900.0), Logits(-2.0, 2.0)];
                let range = self.rng.of(&range);
                self.input("x", &x, range);
                self.input("t", &n, Index(classes));
                if kind == "softmax_xent" {
                    self.node("y", kind, &format!("%x, %t, classes={classes}"), &n);
                } else {
                    self.input("d", &n, any);
                    self.node("y", kind, &format!("%x, %t, %d, classes={classes}"), &x);
                }
            }
            "dropout" => {
                let s = self.shape(1, 4);
                self.input("x", &s, any);
                let [step, run] = [100, 1 << 24].map(|n| format!("{}.0", self.rng.pick(n)));
                self.node("step", "const", &step, &[]);
                self.node("run", "const", &run, &[]);
                let (p, seed) = (
                    self.rng.of(&["0.0", "0.1", "0.5", "0.9"]),
                    self.rng.pick(1 << 31),
                );
                self.node(
                    "y",
                    kind,
                    &format!("%x, %step, %run, p={p}, seed={seed}"),
                    &s,
                );
            }
            // A gather whose table also has another gradient adds to that.
            "tied table" => {
                let (v, c, t) = (self.dim(), self.dim(), self.dim());
                self.input("t", &[v, c], any);
                self.input("i", &[t], Index(v));
                self.node("e", "gather", "%t, %i, axis=0", &[t, c]);
                self.node("y", "matmul", "%e, %t, tb", &[t, v]);
            }
            "conv2d" | "conv2d_input_bwd" | "conv2d_weight_bwd" => {
                let [n, c, o, stride] = [(); 4].map(|()| 1 + self.rng.pick(2));
                let (mut x, mut w, mut y) = (vec![n, c], vec![o, c], vec![n, o]);
                for _ in 0..2 {
                    let (k, out) = (self.dim(), self.dim());
                    // With a stride the last rows can be under no filter.
                    x.push((out - 1) * stride + k + self.rng.pick(stride));
                    w.push(k);
                    y.push(out);
                }
                let (a, b, out) = match kind {
                    "conv2d" => (("x", &x), ("w", &w), &y),
                    "conv2d_input_bwd" => (("d", &y), ("w", &w), &x),
                    _ => (("d", &y), ("x", &x), &w),
                };
                self.input(a.0, a.1, any);
                self.input(b.0, b.1, any);
                let args = format!("%{}, %{}, stride={stride}", a.0, b.0);
                self.node("y", kind, &args, out);
            }
            _ => unreachable!("{kind} is not in KINDS"),
        }
    }
}

fn generate(kind: &'static str, seed: u64, most: usize) -> Case {
    let place = KINDS.iter().position(|k| *k == kind).unwrap() as u64;
    let mut g = Gen {
        // Not the number of kinds: a new one keeps the values of the others.
        rng: Rng(seed.wrapping_mul(41).wrapping_add(place)),
        most,
        inputs: Vec::new(),
        body: String::new(),
    };
    g.write(kind);
    let inputs = std::mem::take(&mut g.inputs);
    let (mut graph, mut nodes) = (String::new(), String::new());
    let mut values = Vec::new();
    for (name, shape, v) in &inputs {
        let index = matches!(v, Values::Index(_));
        let ty = format!("{}{}", if index { "i32" } else { "f32" }, list(shape));
        writeln!(graph, "input {name}: {ty}").unwrap();
        writeln!(nodes, "%{name} = input({name}) : {ty}").unwrap();
        let mut vals = g.values(elems(shape), *v);
        // See the module docs for both.
        match kind {
            "rsqrt" => vals.iter_mut().for_each(|x| *x += 0.0),
            "sqrt" => vals.iter_mut().for_each(|x| *x += f64::from(*x == 0.0)),
            _ => {}
        }
        values.push((name.clone(), vals));
        if !index {
            let vector = g.values(elems(shape), Values::Within(-1.0, 1.0));
            values.push((format!("v.{name}"), vector));
        }
    }
    graph += &format!("{nodes}{}output y = %y\n", g.body);
    let parsed = text::parse(&graph).unwrap_or_else(|e| panic!("{kind} {seed}: {e}\n{graph}"));
    let n = parsed.ty(parsed.output("y").unwrap()).elems();
    for name in ["dy", "v.dy"] {
        values.push((name.into(), g.values(n, Values::Within(-1.0, 1.0))));
    }
    Case {
        kind,
        seed,
        graph,
        values,
    }
}

/// Named results: `y`, `d.NAME` and `h.NAME`.
type Results = Vec<(String, Vec<f64>)>;

/// The results of a case in frugl.
fn frugl(case: &Case) -> Results {
    let bad = |e: &dyn std::fmt::Display| -> ! { panic!("{}: {e}", case.input()) };
    let mut g = text::parse(&case.graph).unwrap_or_else(|e| bad(&e));
    let y = g.output("y").unwrap();
    let mut wrt: Vec<Leaf> = (0..g.inputs.len() as u32)
        .filter(|&i| g.inputs[i as usize].ty.dtype.is_float())
        .map(Leaf::Input)
        .collect();
    let read = |g: &mut Graph, name: &str, like: Leaf| {
        let ty = g.leaf_type(like).unwrap();
        let i = g.add_input(name, ty);
        g.op(Op::Input(i), &[])
    };
    let dy = g.add_input("dy", g.ty(y).clone());
    let seed = g.op(Op::Input(dy), &[]);
    let d = vjp(&mut g, y, seed, &wrt).unwrap_or_else(|e| bad(&e));

    wrt.push(Leaf::Input(dy));
    let names: Vec<String> = (wrt.iter())
        .map(|&w| g.leaf_name(w).unwrap().to_string())
        .collect();
    let mut loss = g.op(Op::Binary(BinaryOp::Mul), &[seed, y]);
    if g.ty(loss).rank() > 0 {
        let all = Op::Reduce {
            op: ReduceOp::Sum,
            axes: (0..g.ty(loss).rank()).collect(),
            keep: false,
        };
        loss = g.op(all, &[loss]);
    }
    let v: Vec<NodeId> = (wrt.iter().zip(&names))
        .map(|(&w, name)| read(&mut g, &format!("v.{name}"), w))
        .collect();
    let h = hvp(&mut g, loss, &wrt, &v).unwrap_or_else(|e| bad(&e));
    g.validate().unwrap_or_else(|e| panic!("{e:?}"));

    let mut env = Env::<f64>::new(&g, 0);
    for (name, vals) in &case.values {
        let shape = g.leaf_type(g.lookup(name).unwrap()).unwrap().shape;
        env.set(&g, name, Tensor::from_f64(shape, vals)).unwrap();
    }
    let vals = eval_nodes(&g, &env).unwrap_or_else(|e| bad(&e));
    let mut out = vec![("y".to_string(), vals[y.index()].to_f64())];
    for (what, nodes) in [("d", &d), ("h", &h)] {
        for ((node, name), &w) in nodes.iter().zip(&names).zip(&wrt) {
            // Without a node the derivative is 0 everywhere.
            let vals = match node {
                Some(n) => vals[n.index()].to_f64(),
                None => vec![0.0; g.leaf_type(w).unwrap().elems()],
            };
            out.push((format!("{what}.{name}"), vals));
        }
    }
    out
}

impl Case {
    fn name(&self) -> String {
        format!("{} {}", self.kind, self.seed)
    }

    /// The case as `torch_reference.py` reads it.
    fn input(&self) -> String {
        let mut s = format!("case {}\n{}", self.name(), self.graph);
        for (name, vals) in &self.values {
            write!(s, "set {name}").unwrap();
            vals.iter().for_each(|v| write!(s, " {v:?}").unwrap());
            s.push('\n');
        }
        s
    }

    /// Where frugl differs from the `want` of PyTorch.
    fn compare(&self, want: &str) -> Result<(), String> {
        let got = frugl(self);
        let mut lines = want.lines();
        if lines.next() != Some(&self.name()) {
            return Err(format!("PyTorch has no values for {}", self.name()));
        }
        for (name, got) in &got {
            let mut words = lines.next().unwrap_or("").split(' ');
            let label = words.next();
            let want: Vec<f64> = words.map(|w| w.parse().unwrap()).collect();
            if label != Some(name) || want.len() != got.len() {
                return Err(format!("PyTorch has no `{name}` of {} values", got.len()));
            }
            // Where terms cancel, what is left of their rounding differs.
            let most = want.iter().filter(|w| w.is_finite());
            let lost = 1e-12 * most.fold(1.0, |m: f64, w| m.max(w.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                // The second derivative of a division by 0, see the module docs.
                let pole = self.kind == "div" && name.starts_with("h.") && g.is_infinite();
                let same = g == w || (w.is_nan() && (g.is_nan() || pole));
                if !same
                    && (g - w).abs().partial_cmp(&(1e-9 * w.abs() + lost))
                        != Some(std::cmp::Ordering::Less)
                {
                    return Err(format!("{name}[{i}] is {g:?}, in PyTorch {w:?}"));
                }
            }
        }
        Ok(())
    }
}

/// The results of the cases in PyTorch.
fn torch(cases: &[Case]) -> String {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/torch_reference.py");
    let mut python = Command::new("python3")
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("python3 runs");
    // The script prints nothing before it has read everything.
    let all: String = cases.iter().map(Case::input).collect();
    python
        .stdin
        .take()
        .unwrap()
        .write_all(all.as_bytes())
        .unwrap();
    let out = python.wait_with_output().unwrap();
    assert!(out.status.success(), "{script} failed, it needs PyTorch");
    String::from_utf8(out.stdout).unwrap()
}

/// The cases that differ, each with where it does.
fn differences(cases: &[Case], want: &str) -> Vec<String> {
    let want: Vec<&str> = want.split("case ").skip(1).collect();
    assert_eq!(want.len(), cases.len(), "cases in PyTorch and here");
    (cases.iter().zip(want))
        .filter_map(|(c, want)| Some(format!("{}\n{}", c.compare(want).err()?, c.input())))
        .collect()
}

fn report(failed: &[String]) {
    let few = failed[..failed.len().min(5)].join("\n");
    assert!(failed.is_empty(), "{} cases differ:\n{few}", failed.len());
}

#[test]
fn against_stored_values() {
    let cases: Vec<Case> = (KINDS.iter())
        .flat_map(|&kind| (0..STORED).map(move |seed| generate(kind, seed, 3)))
        .collect();
    if std::env::var_os("FRUGL_BLESS").is_some() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/torch_golden.txt");
        std::fs::write(file, torch(&cases)).unwrap();
        return;
    }
    report(&differences(&cases, GOLDEN));
}

/// New seeds for `FRUGL_TORCH_SECONDS` seconds, or 60.
#[test]
#[ignore = "needs Python with PyTorch, see the module docs"]
fn against_pytorch_for_a_time() {
    let var = |name: &str, or: u64| match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("{name} is `{v}`")),
        Err(_) => or,
    };
    let start = var("FRUGL_TORCH_SEED", 1_000_000);
    let end = start.saturating_add(var("FRUGL_TORCH_COUNT", u64::MAX));
    let until = Instant::now() + Duration::from_secs(var("FRUGL_TORCH_SECONDS", 60));
    let mut seed = start;
    let mut failed = Vec::new();
    while seed < end && Instant::now() < until {
        let seeds = seed..end.min(seed + 50);
        seed = seeds.end;
        let cases: Vec<Case> = (KINDS.iter())
            .flat_map(|&kind| {
                seeds
                    .clone()
                    .map(move |s| generate(kind, s, 3 + s as usize % 4))
            })
            .collect();
        failed.extend(differences(&cases, &torch(&cases)));
    }
    let cases = (seed - start) * KINDS.len() as u64;
    println!("{cases} cases, {} differ", failed.len());
    report(&failed);
}

/// Every op with a backward rule has cases. A new op has to be added to the
/// match, and to [`KINDS`] if it has a rule.
#[test]
fn every_rule_has_cases() {
    let has_rule = |op: &Op| match op {
        Op::Binary(b) => !b.is_comparison(),
        Op::Unary(_)
        | Op::Where
        | Op::Cast
        | Op::Reshape
        | Op::Permute(_)
        | Op::Broadcast
        | Op::Slice { .. }
        | Op::Pad { .. }
        | Op::Concat { .. }
        | Op::Reduce { .. }
        | Op::MatMul { .. }
        | Op::DecayMul { .. }
        | Op::DecaySolve { .. }
        | Op::Conv2d { .. }
        | Op::Conv2dInputBwd { .. }
        | Op::Conv2dWeightBwd { .. }
        | Op::Gather { .. }
        | Op::ScatterAdd { .. }
        | Op::Softmax
        | Op::SoftmaxBwd
        | Op::CausalMask { .. }
        | Op::SoftmaxXent { .. }
        | Op::SoftmaxXentBwd { .. }
        | Op::Dropout { .. } => true,
        Op::Param(_)
        | Op::State(_)
        | Op::Input(_)
        | Op::Scalar(_)
        | Op::Const(_)
        | Op::Iota { .. }
        | Op::MatMulAdd { .. }
        | Op::PutAlongAxis { .. }
        | Op::Random { .. }
        | Op::StopGradient => false,
    };
    let mut seen = BTreeSet::new();
    for kind in KINDS {
        for seed in 0..STORED {
            let g = text::parse(&generate(kind, seed, 3).graph).unwrap();
            let ops = g.nodes.iter().filter(|n| has_rule(&n.op));
            seen.extend(ops.map(|n| n.op.name()));
        }
    }
    let binary = BinaryOp::ALL.iter().filter(|b| !b.is_comparison());
    let elementwise = UnaryOp::ALL.iter().map(|u| u.name());
    for name in elementwise.chain(binary.map(|b| b.name())) {
        assert!(seen.contains(name), "no case for {name}");
    }
    // The 10 unary and 7 binary ops and the others of the match, where a
    // reduction is a sum or a max.
    assert_eq!(seen.len(), 17 + 24, "{seen:?}");
}
