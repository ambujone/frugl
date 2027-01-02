//! A seeded generator of small `.frugl` programs, and the training step of
//! such a program.
//!
//! [`program::generate`](crate::program::generate) writes Graph IR, so the
//! front end, the optimizers that a program writes and the clauses of a
//! `train` block never meet its programs. These programs go the way of
//! `frugl train`: the front end checks, folds, inlines and unrolls them,
//! autodiff builds the step with the program's own optimizer and the rest
//! is the build of [`crate::check_step`].

use crate::program::{Feed, Program, STEPS};
use crate::run::{Failure, fail};
use crate::support::Rng;
use frugl_autodiff::{StepOptions, Template, build_template_step_with};
use frugl_ir::{DType, Graph, Op};
use std::fmt::Write;

/// The program of `seed`.
pub fn generate(seed: u64) -> String {
    let mut rng = Rng::seeded(seed ^ 0x5EED_F00D);
    let c = rng.of(&[2, 3, 4, 4, 6, 8, 8, 16]);
    let mut s = Source {
        b: rng.of(&[1, 2, 2, 3, 4]),
        t: rng.of(&[1, 2, 3, 4, 5, 8]),
        c,
        v: rng.of(&[2, 3, 5, 8, 11, 16]),
        l: rng.of(&[1, 2, 2, 3]),
        tokens: !rng.one_in(4),
        rng,
        text: String::new(),
        lets: 0,
        params: Vec::new(),
        helpers: Vec::new(),
    };
    s.write();
    s.text
}

struct Source {
    rng: Rng,
    b: usize,
    t: usize,
    c: usize,
    v: usize,
    l: usize,
    /// Whether the data is tokens, else columns.
    tokens: bool,
    text: String,
    lets: usize,
    /// The params of the model besides the fixed ones, with their shapes.
    params: Vec<(String, Vec<usize>)>,
    /// The generic helpers: name and whether it takes a weight of the last
    /// axis.
    helpers: Vec<(String, bool)>,
}

/// A value in the body of a function: its name and its shape.
#[derive(Clone)]
struct Val {
    name: String,
    shape: Vec<usize>,
}

impl Source {
    fn write(&mut self) {
        let (b, t, c, v, l) = (self.b, self.t, self.c, self.v, self.l);
        let mut consts =
            format!("const B = {b};  const T = {t};  const C = {c};  const L = {l};\n");
        // Numbers the front end folds.
        match self.rng.pick(4) {
            0 => consts += &format!("const V = {} + {};\n", v - 1, 1),
            1 => consts += &format!("const V = floor({} / 2) + {};\n", 2 * v + 1, 0),
            2 => consts += &format!("const V = {} % {};\n", v, v + 3),
            _ => consts += &format!("const V = {v};\n"),
        }
        consts += "const HALF = 2 ** -1;  const W = max(1, C - 1);\n";
        self.text += &consts;
        self.model();
        let helpers = self.rng.pick(4);
        for k in 0..helpers {
            self.helper(k);
        }
        self.forward();
        self.optimizers();
        self.train();
    }

    fn std(&mut self) -> String {
        self.rng
            .of(&[
                "normal(0.5)",
                "normal(0.1)",
                "ones",
                "zeros",
                "normal(1.0 / sqrt(C))",
            ])
            .to_string()
    }

    fn model(&mut self) {
        let mut m = String::from("model M {\n");
        if self.tokens {
            let s = self.rng.of(&["normal(0.5)", "normal(1.0)"]);
            m += &format!("  param wte: f32[V, C] = {s};\n");
        }
        let s = self.rng.of(&["normal(0.3)", "normal(1.0 / sqrt(C))"]);
        m += &format!("  param w: f32[L, C, C] = {s};\n");
        let s = self.std();
        m += &format!("  param g: f32[L, C] = {s};\n");
        if !self.tokens {
            m += "  param head: f32[C] = normal(0.5);\n";
        }
        for k in 0..self.rng.pick(3) {
            let o = self.rng.of(&[1, 2, 3, 5, 8, self.c]);
            let shape = vec![o, self.c];
            let s = self.std();
            m += &format!("  param p{k}: f32[{o}, C] = {s};\n");
            self.params.push((format!("p{k}"), shape));
        }
        if self.rng.one_in(3) {
            let k = self.rng.of(&[1, 3]);
            let o = self.rng.of(&[1, 2]);
            m += &format!("  param f: f32[{o}, 1, {k}, {k}] = normal(0.3);\n");
            self.params.push(("f".into(), vec![o, 1, k, k]));
        }
        m += "}\n\n";
        self.text += &m;
    }

    /// A generic function of `x: f32[..N, D]`, maybe with a weight `w:
    /// f32[D]`, that returns a value of the shape of `x`.
    fn helper(&mut self, k: usize) {
        let name = format!("h{k}");
        let with_w = self.rng.one_in(2);
        let mut body = String::new();
        let mut last = "x".to_string();
        for i in 0..1 + self.rng.pick(4) {
            let e = match self.rng.pick(9) {
                0 => format!("tanh({last})"),
                1 => format!("{last} - mean({last}, -1, keep)"),
                2 => format!("{last} * rsqrt(mean({last} * {last}, -1, keep) + 1e-2)"),
                3 => format!("softmax({last})"),
                4 => format!("where({last} > 0.0, {last}, {last} * 0.1)"),
                5 => format!("max({last}, axis = -1, keep) - {last}"),
                6 => format!("(({last} as bf16) as f32) * HALF"),
                7 => format!("{last} * topk({last}, 1).values"),
                _ => format!("0.5 * {last} * (1.0 + tanh({last}))"),
            };
            writeln!(body, "  let y{i} = {e};").unwrap();
            last = format!("y{i}");
        }
        let (sig, ret) = match with_w {
            true => (", w: f32[D]", format!("{last} * w")),
            false => ("", last),
        };
        writeln!(
            self.text,
            "fn {name}[..N, D](x: f32[..N, D]{sig}) -> f32[..N, D] {{\n{body}  return {ret};\n}}\n"
        )
        .unwrap();
        self.helpers.push((name, with_w));
    }

    fn fresh(&mut self) -> String {
        self.lets += 1;
        format!("a{}", self.lets)
    }

    /// Text of a shape with the names of the constants where they fit.
    fn dims(&mut self, shape: &[usize]) -> String {
        let named = [(self.b, "B"), (self.t, "T"), (self.c, "C")];
        let d: Vec<String> = (shape.iter())
            .map(|&d| match named.iter().find(|n| n.0 == d) {
                Some(n) if !self.rng.one_in(4) => n.1.to_string(),
                _ => d.to_string(),
            })
            .collect();
        d.join(", ")
    }

    /// One `let` in the body of a layer, from the values in `vals`, whose
    /// first is `[B, T, C]`. Returns the new value.
    fn op(&mut self, vals: &[Val], layer: &str, out: &mut String) -> Val {
        let x = self.rng.of(vals);
        let full = vec![self.b, self.t, self.c];
        let same = |v: &Val| v.shape == x.shape;
        let name = self.fresh();
        let xn = x.name.clone();
        let (e, shape) = match self.rng.pick(28) {
            0 => {
                let u = self.rng.of(&["tanh", "sin", "cos", "abs"]);
                (format!("{u}({xn})"), x.shape.clone())
            }
            1 => (
                format!("sqrt(abs({xn}) + 1.0) - log(1.0 + {xn} * {xn})"),
                x.shape.clone(),
            ),
            2 => (
                format!("recip(2.0 + abs({xn})) * exp(-{xn} * {xn})"),
                x.shape.clone(),
            ),
            3 => {
                let ys: Vec<Val> = vals.iter().filter(|v| same(v)).cloned().collect();
                let y = self.rng.of(&ys).name;
                let op = self.rng.of(&["+", "-", "*"]);
                (format!("{xn} {op} {y}"), x.shape.clone())
            }
            4 => (
                format!("max({xn}, -0.5) + min(0.25, {xn})"),
                x.shape.clone(),
            ),
            5 if x.shape.last() == Some(&self.c) => {
                let t = if self.rng.one_in(2) { ".T" } else { "" };
                (format!("{xn} @ m.w[{layer}]{t}"), x.shape.clone())
            }
            6 if x.shape.last() == Some(&self.c) => (
                format!("{xn} * m.g[{layer}] + m.g[{layer}, 0]"),
                x.shape.clone(),
            ),
            7 if x.shape == full && self.t > 1 => {
                let w = self
                    .rng
                    .of(&["", ", window = 1", ", window = 2", ", window = W"]);
                let fill = self.rng.of(&["softmax", "softmax", ""]);
                let s = format!(
                    "causal_mask({xn} @ {xn}.T * {}{w})",
                    1.0 / (self.c as f64).sqrt()
                );
                match fill {
                    "" => (format!("tanh({s}) @ {xn}"), full.clone()),
                    _ => (format!("softmax({s}) @ {xn}"), full.clone()),
                }
            }
            8 => {
                let keep = self.rng.of(&["-1", "axis = -1", "1"]);
                let red = self.rng.of(&["mean", "sum", "max", "min"]);
                let axis = match (red, keep) {
                    ("max" | "min", "-1" | "1") => format!("axis = {keep}"),
                    _ => keep.to_string(),
                };
                (format!("{xn} - {red}({xn}, {axis}, keep)"), x.shape.clone())
            }
            9 if x.shape == full && self.c > 1 => {
                let k = 1 + self.rng.pick(self.c - 1);
                (
                    format!("concat({xn}[:, :, {k}:], {xn}[:, :, :{k}] * 0.5, axis = -1)"),
                    full.clone(),
                )
            }
            10 if x.shape == full => {
                let n = self.rng.pick(self.t + 1);
                let axis = self.rng.of(&["1", "axis = 1", "axis = -2"]);
                (format!("shift({xn}, {n}, {axis}) + {xn}"), full.clone())
            }
            11 if x.shape == full => {
                let d = self.dims(&[self.b * self.t, self.c]);
                let back = self.dims(&full);
                (
                    format!("reshape(reshape({xn}, {d}) @ m.w[{layer}].T, {back})"),
                    full.clone(),
                )
            }
            12 if x.shape == full => (
                format!("{xn}.permute(0, 2, 1).permute(0, 2, 1) + {xn}[:, -1:] * 0.5"),
                full.clone(),
            ),
            13 if !self.helpers.is_empty() && x.shape.last() == Some(&self.c) => {
                let (h, w) = self.rng.of(&self.helpers.clone());
                match w {
                    true => (format!("{h}({xn}, m.g[{layer}])"), x.shape.clone()),
                    false => (format!("{xn}.{h}()"), x.shape.clone()),
                }
            }
            14 if x.shape.last() == Some(&self.c) && self.params.iter().any(|p| p.1.len() == 2) => {
                let ps: Vec<_> = self
                    .params
                    .iter()
                    .filter(|p| p.1.len() == 2)
                    .cloned()
                    .collect();
                let (p, s) = self.rng.of(&ps);
                let mut shape = x.shape.clone();
                *shape.last_mut().unwrap() = s[0];
                (format!("{xn} @ m.{p}.T"), shape)
            }
            15 if x.shape.last() != Some(&self.c) && x.shape.len() == 3 => {
                // Back to the width of the model.
                (
                    format!("sum({xn}, -1, keep) * ones({})", self.dims(&full)),
                    full.clone(),
                )
            }
            16 if x.shape.last().is_some_and(|&d| d > 1) => {
                let k = 1 + self.rng.pick(x.shape[x.shape.len() - 1]);
                (
                    format!("{xn} - min(topk({xn}, {k}).values, axis = -1, keep)"),
                    x.shape.clone(),
                )
            }
            17 => {
                let d = self.rng.of(&["bf16", "f16"]);
                (
                    format!("(({xn} * 3.0) as {d}) as f32 + (({xn} * 4.0) as i32) as f32 * 0.1"),
                    x.shape.clone(),
                )
            }
            18 => {
                let p = self.rng.of(&["0.0", "0.1", "0.5"]);
                (format!("dropout({xn}, {p})"), x.shape.clone())
            }
            19 if x.shape == full => {
                let g = format!("-abs({xn}[:, :, 0]) * 0.5");
                let f = self.rng.of(&["decay_mul", "decay_solve"]);
                (
                    format!("{f}({xn} * 0.3, {xn} * 0.3, {xn}, {g})"),
                    full.clone(),
                )
            }
            20 if x.shape == full && self.params.iter().any(|p| p.0 == "f") => {
                let k = self.params.iter().find(|p| p.0 == "f").unwrap().1[2];
                let pad = (k - 1) / 2;
                let back = self.dims(&full);
                let conv =
                    format!("conv2d(reshape({xn}, B, 1, T, C), m.f, stride = 1, padding = {pad})");
                (
                    format!("reshape(sum({conv}, 1, keep), {back})"),
                    full.clone(),
                )
            }
            21 if x.shape == full => {
                // A turn of the axes and back, whose gradient needs the
                // inverse of the turn.
                let (to, back) = self.rng.of(&[
                    ("1, 2, 0", "2, 0, 1"),
                    ("2, 0, 1", "1, 2, 0"),
                    ("0, 2, 1", "0, 2, 1"),
                ]);
                (
                    format!("permute(tanh(permute({xn}, {to})) * 2.0, {back})"),
                    full.clone(),
                )
            }
            22 if x.shape == full && self.c >= 3 => {
                let k = 1 + self.rng.pick(self.c - 2);
                let j = k + 1 + self.rng.pick(self.c - k - 1);
                (
                    format!(
                        "concat({xn}[:, :, :{k}], {xn}[:, :, {k}:{j}] * 2.0, tanh({xn}[:, :, {j}:]), axis = 2)"
                    ),
                    full.clone(),
                )
            }
            23 if x.shape == full => {
                let (b, t, c) = (self.b, self.t, self.c);
                let mid = self.rng.of(&[
                    format!("{b}, {}", t * c),
                    format!("{t}, {b}, {c}"),
                    format!("{}", b * t * c),
                ]);
                let back = self.dims(&full);
                (
                    format!("reshape(tanh(reshape({xn}, {mid})), {back})"),
                    full.clone(),
                )
            }
            24 if x.shape == full && self.tokens && self.c <= self.v => {
                let k = 1 + self.rng.pick(self.c.min(3));
                (
                    format!("sum(m.wte[topk({xn}, {k}).indices], 2) * 0.5 + {xn}"),
                    full.clone(),
                )
            }
            25 => (
                format!("(({xn} > 0.0) as f32) * {xn} + (({xn} < -0.5) as f32)"),
                x.shape.clone(),
            ),
            26 if x.shape == full => (
                format!("{xn} - reshape(sum({xn}, 1), B, 1, C) / T"),
                full.clone(),
            ),
            _ => {
                let ys: Vec<Val> = vals.iter().filter(|v| same(v)).cloned().collect();
                let y = self.rng.of(&ys).name;
                let c = self.rng.of(&["0.0", "0.5", "-0.3"]);
                (
                    format!("where({xn} > {c}, {xn}, {y} * HALF)"),
                    x.shape.clone(),
                )
            }
        };
        let ann = match self.rng.one_in(4) {
            true => format!(": f32[{}]", self.dims(&shape)),
            false => String::new(),
        };
        writeln!(out, "    let {name}{ann} = {e};").unwrap();
        Val { name, shape }
    }

    fn forward(&mut self) {
        let full = vec![self.b, self.t, self.c];
        let input = match self.tokens {
            true => "idx: i32[B, T]",
            false => "x: f32[B, T, C]",
        };
        let mut body = String::new();
        let start = match self.tokens {
            true => "m.wte[idx]",
            false => "x",
        };
        writeln!(body, "  var h = {start};").unwrap();
        writeln!(body, "  for l in 0..L {{").unwrap();
        let mut vals = vec![Val {
            name: "h".into(),
            shape: full.clone(),
        }];
        let mut text = String::new();
        for _ in 0..1 + self.rng.pick(6) {
            let v = self.op(&vals, "l", &mut text);
            vals.push(v);
        }
        // The value of the layer must have the shape of `h`.
        let ends: Vec<Val> = vals.iter().filter(|v| v.shape == full).cloned().collect();
        let end = self.rng.of(&ends).name;
        body += &text;
        match self.rng.pick(3) {
            0 => writeln!(
                body,
                "    if l % 2 == 0 {{ h = h + {end}; }} else {{ h = h - {end} * 0.5; }}"
            )
            .unwrap(),
            1 => writeln!(body, "    h = h + tanh({end});").unwrap(),
            _ => writeln!(body, "    h = {end} + h * m.g[l];").unwrap(),
        }
        body += "  }\n";
        let (ret, out) = match self.tokens {
            true => ("f32[B, T, V]", "h @ m.wte.T"),
            false => ("f32[B, T]", "sum(h * m.head, -1)"),
        };
        writeln!(body, "  return {out};").unwrap();
        writeln!(
            self.text,
            "fn forward(m: M, {input}) -> {ret} {{\n{body}}}\n"
        )
        .unwrap();
    }

    fn optimizers(&mut self) {
        let opts = [
            "optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }",
            "optimizer Mom(lr: f32, mu: f32 = 0.9) {\n  state m = zeros;\n  step(p, g, t) {\n    m = mu * m + g;\n    p = p - lr * where(t < 2.0, g, m);\n  }\n}",
            "optimizer Lion(lr: f32, b1: f32 = 0.9, wd: f32 = 0.01) {\n  state m = zeros;\n  step(p, g, t) {\n    let u = b1 * m + (1.0 - b1) * g;\n    p = p - lr * (where(u > 0.0, 1.0, where(u < 0.0, -1.0, 0.0)) + wd * p);\n    m = 0.99 * m + 0.01 * g;\n  }\n}",
            "optimizer Cos(lr: f32) {\n  step(p, g, t) {\n    let rate = lr * (0.55 + 0.45 * cos(3.14159265 * t / 10.0));\n    p = p - rate * g / (1.0 + abs(g));\n  }\n}",
        ];
        let k = self.rng.pick(opts.len() + 1);
        if k < opts.len() {
            writeln!(self.text, "{}\n", opts[k]).unwrap();
        }
        if self.rng.one_in(3) {
            self.text += "optimizer Ortho(lr: f32) {\n  state m = zeros;\n  step[R, K](p: f32[R, K], g, t) {\n    m = 0.9 * m + g;\n    var x = m / (sqrt(sum(m * m)) + 1e-7);\n    for i in 0..2 {\n      let a = x @ x.T;\n      x = 1.5 * x - 0.5 * a @ x;\n    }\n    p = p - lr * x;\n  }\n}\n\n";
        }
    }

    fn train(&mut self) {
        let named = ["SGD", "Mom", "Lion", "Cos"];
        let opt = named
            .iter()
            .find(|n| self.text.contains(&format!("optimizer {n}(")))
            .map_or("AdamW(lr = 1e-2, wd = 0.1)".to_string(), |n| {
                format!("{n}(lr = 0.05)")
            });
        let mut t = String::from("train fuzz {\n  model M;\n");
        if self.tokens {
            t += "  data train = tokens(\"none.txt\", B, T);\n";
            let classes = 1 + self.rng.pick(self.v);
            let classes = match classes == self.v {
                true => "V".to_string(),
                false => classes.to_string(),
            };
            match self.rng.pick(3) {
                0 => writeln!(t, "  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = {classes}));").unwrap(),
                1 => writeln!(t, "  loss sum(cross_entropy(forward(model, batch.idx), batch.tgt, classes = {classes})) / (B * T);").unwrap(),
                _ => t += "  loss mean(forward(model, batch.idx) ** 2) + mean(cross_entropy(forward(model, batch.idx), batch.tgt));\n",
            }
        } else {
            t += "  data train = columns(\"none.safetensors\");\n  batch x: f32[B, T, C], y: f32[B, T];\n";
            t += "  loss mean((forward(model, batch.x) - batch.y) ** 2);\n";
        }
        let mut opt_line = format!("  optimizer {opt}");
        if self.text.contains("optimizer Ortho(")
            && self.params.iter().any(|p| p.0.starts_with('p'))
        {
            opt_line += " with Ortho(lr = 0.02) for p*";
        }
        writeln!(t, "{opt_line};").unwrap();
        if self.rng.one_in(4) {
            t += "  freeze g;\n";
        }
        if self.rng.one_in(4) {
            t += "  clip_grad_norm 0.5;\n";
        }
        if self.rng.one_in(4) {
            t += "  accumulate 2;\n";
        }
        t += "}\n";
        self.text += &t;
    }
}

/// The training step of the program `src` as `frugl train` builds it, with
/// random inputs of `seed`. A program that the front end rejects fails
/// with the kind `front`.
pub fn step_of(src: &str, seed: u64) -> Result<(Program, Graph), Failure> {
    let m = match frugl_front::compile(src) {
        Ok(m) => m,
        Err(d) => return fail("front", frugl_front::render_all(&d, "program.frugl", src)),
    };
    let (Some(train), Some(opt)) = (&m.train, &m.step) else {
        return fail("front", "the program trains nothing");
    };
    let groups: Vec<(&[String], Template)> = (opt.groups.iter())
        .map(|g| (&g.params[..], template(&g.optimizer, &g.graph, &g.at)))
        .collect();
    let o = StepOptions {
        frozen: train.frozen.clone(),
        clip_grad_norm: train.clip_grad_norm,
        accumulate: train.accumulate,
        ..StepOptions::default()
    };
    let mut g = match build_template_step_with(
        &m.graph,
        "loss",
        template(&opt.optimizer, &opt.graph, &opt.at),
        &groups,
        &o,
    ) {
        Ok(s) => s.graph,
        Err(e) => return fail("autodiff", e),
    };
    // The step number has the name that the program's `step` gives it.
    let t = opt.graph.scalars[0].name.clone();
    if let Some(s) = g.scalars.iter_mut().find(|s| s.name == t) {
        s.name = "t".into();
    }
    let mut rng = Rng::seeded(seed);
    let mut feeds = vec![Feed::new(); STEPS];
    for i in &g.inputs {
        let n = i.ty.elems();
        let bound = index_bound(&g, &i.name);
        for f in &mut feeds {
            let v = match i.ty.dtype {
                DType::I32 => (0..n).map(|_| rng.pick(bound) as f64).collect(),
                _ => (0..n).map(|_| rng.uniform() * 1.5).collect(),
            };
            f.insert(i.name.clone(), v);
        }
    }
    let mut scalars = opt.values.clone();
    scalars.retain(|(n, _)| g.scalars.iter().any(|s| s.name == *n) && n != "t");
    let p = Program {
        seed,
        graph: m.graph.clone(),
        feeds,
        trains: true,
        exact: false,
        scalars,
    };
    Ok((p, g))
}

/// The step of an optimizer, as [`build_template_step_with`] takes it.
fn template<'a>(name: &'a str, graph: &'a Graph, at: &'a [Graph]) -> Template<'a> {
    match at {
        [] => Template::Each(graph),
        steps => Template::At { name, steps },
    }
}

/// The most values that the i32 input `name` of `g` may take: the fewest
/// rows of a table it gathers from and classes of a cross entropy it is the
/// target of.
fn index_bound(g: &Graph, name: &str) -> usize {
    let Some(i) = g.inputs.iter().position(|x| x.name == name) else {
        return 2;
    };
    let mut reads = vec![false; g.nodes.len()];
    let mut bound = usize::MAX;
    for (k, n) in g.nodes.iter().enumerate() {
        if n.op == Op::Input(i as u32) {
            reads[k] = true;
            continue;
        }
        let from = |a: usize| n.args.get(a).is_some_and(|x| reads[x.index()]);
        match &n.op {
            Op::Reshape | Op::Broadcast | Op::Permute(_) | Op::Slice { .. } if from(0) => {
                reads[k] = true;
            }
            Op::Gather { axis } if from(1) => {
                bound = bound.min(g.ty(n.args[0]).shape[*axis]);
            }
            Op::SoftmaxXent { classes } if from(1) => bound = bound.min(*classes),
            _ => {}
        }
    }
    if bound == usize::MAX { 2 } else { bound.max(1) }
}
