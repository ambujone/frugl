//! The ops of PyTorch as expressions of frugl.

use super::archive::{self, Archive, SAVE, Tensor};
use super::fold::{self, Array, broadcast, number};
use super::*;
use crate::json::Json;
use std::collections::{HashMap, HashSet};

const GELU: &str = "
// GELU as `nn.GELU()` computes it, to the rounding of f32.
fn gelu_exact[..S](x: f32[..S]) -> f32[..S] {
  let z = abs(x) * sqrt(0.5);
  let u = recip(1.0 + 0.3275911 * z);
  let poly = 0.254829592 + u * (-0.284496736 + u * (1.421413741 + u * (-1.453152027 + u * 1.061405429)));
  return max(x, 0.0) - 0.5 * abs(x) * u * poly * exp(-z * z);
}
";
const SIGMOID: &str = "
fn sigmoid[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 + 0.5 * tanh(0.5 * x);
}
";
const SILU: &str = "
fn silu[..S](x: f32[..S]) -> f32[..S] {
  return x * (0.5 + 0.5 * tanh(0.5 * x));       // x * sigmoid(x), without exp overflow
}
";
const RELU: &str = "
// With a slope of 0 at 0, as in PyTorch. `max` splits the slope of a tie.
fn relu[..S](x: f32[..S]) -> f32[..S] {
  return where(x > 0.0, x, 0.0);
}
";
const AT_LEAST: &str = "
fn at_least[..S](x: f32[..S], low: f32) -> f32[..S] {
  return where(x > low, x, low);
}
";
const AT_MOST: &str = "
fn at_most[..S](x: f32[..S], high: f32) -> f32[..S] {
  return where(x < high, x, high);
}
";
const LOG_SOFTMAX: &str = "
fn log_softmax[..N, D](x: f32[..N, D]) -> f32[..N, D] {
  let y = x - max(x, axis = -1, keep);
  return y - log(sum(exp(y), axis = -1, keep));
}
";
const LAYER_NORM: &str = "
fn layer_norm[..N, D](x: f32[..N, D], eps: f32) -> f32[..N, D] {
  let y = x - mean(x, -1, keep);
  return y * rsqrt(mean(y * y, -1, keep) + eps);
}
";
const RMS_NORM: &str = "
fn rms_norm[..N, D](x: f32[..N, D], eps: f32) -> f32[..N, D] {
  return x * rsqrt(mean(x * x, -1, keep) + eps);
}
";

/// Known values with more elements than this are let go early, and with more
/// than this many they are not computed.
const BIG: usize = 1 << 16;
const HUGE: usize = 1 << 28;

/// What an op of the graph reads and gives.
struct Op<'j> {
    /// Its name in PyTorch, such as `view`.
    name: &'j str,
    args: HashMap<&'j str, &'j Json>,
    outs: Vec<&'j str>,
    module: String,
    /// The variable of the model's code that it is for.
    variable: String,
    /// The place in the model for an error.
    place: String,
}

/// A value of the graph as an expression.
#[derive(Clone)]
struct Value {
    expr: Expr,
    /// The shape in PyTorch.
    shape: Vec<usize>,
    /// The shape of the expression, which broadcasts to it.
    bare: Vec<usize>,
    /// `f32`, `i32` or `bool`.
    kind: &'static str,
}

struct Writer<'j> {
    archive: &'j Archive,
    metas: HashMap<&'j str, &'j Json>,
    /// The values that need neither tokens nor params.
    known: HashMap<&'j str, Array>,
    values: HashMap<&'j str, Value>,
    /// The tensor in the archive of each param.
    placed: Vec<Tensor>,
    /// The shapes of the arguments that the op read so far.
    read: Vec<Vec<usize>>,
    g: Graph,
}

impl<'j> Op<'j> {
    fn read(n: &'j Json) -> Option<Op<'j>> {
        let target = n.get("target")?.as_str()?;
        let name = match target.strip_prefix("torch.ops.aten.") {
            // `x.view(torch.int32)` reads the same bytes as another dtype.
            Some("view.dtype") => target,
            Some(name) => name.split('.').next()?,
            None => target,
        };
        let mut args = HashMap::new();
        for a in items(n.get("inputs")) {
            let arg = a.get("arg")?;
            if arg.get("as_none").is_none() {
                args.insert(a.get("name")?.as_str()?, arg);
            }
        }
        let mut outs = Vec::new();
        for o in items(n.get("outputs")) {
            let all = match o.get("as_tensor") {
                Some(t) => vec![t],
                None => items(o.get("as_tensors")).iter().collect(),
            };
            outs.extend(all.iter().filter_map(|t| t.get("name")?.as_str()));
        }
        let meta = |k: &str| n.get("metadata")?.get(k)?.as_str();
        // `L__self__blocks.0,blocks.0,model.Block` for each module.
        let stack = meta("nn_module_stack").unwrap_or("");
        let last = stack.rsplit(';').next().unwrap_or("");
        let module = last.split(',').nth(1).unwrap_or("").to_string();
        // For each call its place and then its code, if Python has that. The
        // innermost comes last.
        let mut trace = (meta("stack_trace").unwrap_or("").lines().map(str::trim)).peekable();
        let (mut at, mut code) = ("", "");
        while let Some(line) = trace.next() {
            let text = trace.next_if(|l| !l.starts_with("File "));
            if line.starts_with("File ") && !line.contains("/torch/") {
                (at, code) = (line, text.unwrap_or(""));
            }
        }
        // `File "model.py", line 7, in forward`.
        let mut at = at.trim_start_matches("File ").splitn(3, ", ");
        let (file, line) = (at.next().unwrap_or(""), at.next().unwrap_or(""));
        let mut place = String::new();
        if !module.is_empty() {
            place += &format!(" in `{module}`");
        }
        if !line.is_empty() {
            place += &format!(", {line} of {}", file.trim_matches('"'));
        }
        if !code.is_empty() {
            place += &format!(": `{code}`");
        }
        let variable = code.split_once(" = ").map_or("", |(v, _)| v);
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let variable = if variable.chars().all(word) {
            variable
        } else {
            ""
        };
        Some(Op {
            name,
            args,
            outs,
            module,
            variable: variable.into(),
            place,
        })
    }

    /// The names of the tensors it reads.
    fn reads(&self) -> Vec<&'j str> {
        let of = |a: &&'j Json| match a.get("as_tensor") {
            Some(t) => vec![t],
            None => items(a.get("as_tensors")).iter().collect(),
        };
        let all = self.args.values().flat_map(of);
        all.filter_map(|t| t.get("name")?.as_str()).collect()
    }

    fn number(&self, name: &str) -> Option<f64> {
        scalar(self.args.get(name)?)
    }

    fn int(&self, name: &str) -> Option<i64> {
        self.number(name).map(|v| v as i64)
    }

    fn flag(&self, name: &str) -> bool {
        let get = |a: &&Json| a.get("as_bool") == Some(&Json::Bool(true));
        self.args.get(name).is_some_and(get)
    }

    fn ints(&self, name: &str) -> Option<Vec<i64>> {
        let list = self.args.get(name)?.get("as_ints")?;
        items(Some(list))
            .iter()
            .map(|v| Some(plain(v)? as i64))
            .collect()
    }

    /// The axis that argument `name` gives, `or` without it, of `rank` axes.
    fn axis(&self, name: &str, or: i64, rank: usize) -> Result<usize, String> {
        let k = self.int(name).unwrap_or(or);
        axis(k, rank)
    }
}

fn axis(k: i64, rank: usize) -> Result<usize, String> {
    let at = if k < 0 { k + rank as i64 } else { k };
    let at = usize::try_from(at).ok().filter(|&k| k < rank);
    at.ok_or_else(|| format!("axis {k} of a tensor with {rank} axes"))
}

fn items(j: Option<&Json>) -> &[Json] {
    match j {
        Some(Json::Arr(a)) => a,
        _ => &[],
    }
}

fn plain(j: &Json) -> Option<f64> {
    match j {
        Json::Str(s) if s == "Infinity" => Some(f64::INFINITY),
        Json::Str(s) if s == "-Infinity" => Some(f64::NEG_INFINITY),
        _ => j.as_f64(),
    }
}

fn scalar(a: &Json) -> Option<f64> {
    if let Some(Json::Bool(b)) = a.get("as_bool") {
        return Some(*b as u8 as f64);
    }
    ["as_float", "as_int"].iter().find_map(|k| plain(a.get(k)?))
}

fn dims(shape: &[usize]) -> String {
    let all: Vec<_> = shape.iter().map(usize::to_string).collect();
    all.join(", ")
}

fn text(binds: u8, s: impl Into<String>) -> Expr {
    Expr {
        binds,
        pieces: vec![Piece::Text(s.into())],
    }
}

/// `form` with each `{}` replaced by an expression, in parentheses if that
/// binds less than the number next to it.
fn join(binds: u8, form: &str, of: &[(&Expr, u8)]) -> Expr {
    let mut pieces = Vec::new();
    let mut push = |p: Piece| match (pieces.last_mut(), p) {
        (Some(Piece::Text(a)), Piece::Text(b)) => *a += &b,
        (_, p) => pieces.push(p),
    };
    for (k, part) in form.split("{}").enumerate() {
        if k > 0 {
            let (e, min) = of[k - 1];
            match &e.pieces[..] {
                &[Piece::Line(n, _)] => push(Piece::Line(n, min)),
                all => {
                    let open = e.binds < min;
                    if open {
                        push(Piece::Text("(".into()));
                    }
                    all.iter().for_each(|p| push(p.clone()));
                    if open {
                        push(Piece::Text(")".into()));
                    }
                }
            }
        }
        if !part.is_empty() {
            push(Piece::Text(part.into()));
        }
    }
    Expr { binds, pieces }
}

/// Ops on each element, whose arguments broadcast.
const BROADCASTS: [&str; 33] = [
    "abs",
    "add",
    "clamp",
    "clamp_max",
    "clamp_min",
    "cos",
    "div",
    "eq",
    "exp",
    "ge",
    "gelu",
    "gt",
    "le",
    "log",
    "lt",
    "masked_fill",
    "maximum",
    "minimum",
    "mul",
    "ne",
    "neg",
    "pow",
    "reciprocal",
    "relu",
    "rsqrt",
    "rsub",
    "sigmoid",
    "silu",
    "sin",
    "sqrt",
    "sub",
    "tanh",
    "where",
];

/// Ops that give a new tensor, never a view of the memory of another.
const NEW: [&str; 38] = [
    "abs",
    "add",
    "addmm",
    "arange",
    "bmm",
    "cat",
    "clamp",
    "clone",
    "cos",
    "div",
    "embedding",
    "exp",
    "full",
    "gelu",
    "layer_norm",
    "linear",
    "log",
    "masked_fill",
    "matmul",
    "mean",
    "mm",
    "mul",
    "neg",
    "ones",
    "pow",
    "relu",
    "rms_norm",
    "rsqrt",
    "scaled_dot_product_attention",
    "sigmoid",
    "silu",
    "sin",
    "softmax",
    "sqrt",
    "stack",
    "sub",
    "tanh",
    "zeros",
];

/// Names each op that changes a tensor in place, such as `add_`, like the op
/// that gives a new one. That is the same where nothing else reads the tensor.
fn in_place(ops: &mut [Op], out: &str) -> Result<(), String> {
    let mut readers: HashMap<&str, usize> = HashMap::new();
    for op in ops.iter() {
        op.reads()
            .iter()
            .for_each(|r| *readers.entry(r).or_default() += 1);
    }
    let mut own: HashSet<&str> = HashSet::new();
    for op in ops {
        // `detach_` changes no value. A constant of the code comes with it.
        if op.name == "detach_" {
            op.name = "detach";
        }
        // `x |= y` is `__ior__` and `sin(x, out=y)` writes to y.
        let operator = match op.name {
            "__iand__" => Some("__and__"),
            "__ior__" => Some("__or__"),
            "__ixor__" => Some("__xor__"),
            "__ilshift__" => Some("__lshift__"),
            "__irshift__" => Some("__rshift__"),
            _ => None,
        };
        let new = op.name.strip_suffix('_').filter(|n| !n.starts_with('_'));
        let new = new
            .or(operator)
            .or(op.args.contains_key("out").then_some(op.name));
        if let Some(name) = new {
            let changed = op
                .args
                .get("self")
                .and_then(|a| a.get("as_tensor")?.get("name")?.as_str());
            if !changed.is_some_and(|c| {
                own.contains(c) && readers[c] == 1 && c != out && !op.args.contains_key("out")
            }) {
                let why = "it changes a tensor that others may read. Make a new one, as in \
                           `x = x + y` for `x += y`";
                return Err(wrong(op, why));
            }
            op.name = name;
        }
        if NEW.contains(&op.name) {
            own.extend(&op.outs);
        }
    }
    Ok(())
}

/// `e` with its axes in the order `p`.
fn permuted(e: &Expr, p: &[usize]) -> Expr {
    let n = p.len();
    let mut last_two: Vec<_> = (0..n).collect();
    if n >= 2 {
        last_two.swap(n - 2, n - 1);
    }
    let form = match p == last_two {
        true => "{}.T".into(),
        false => format!("{{}}.permute({})", dims(p)),
    };
    join(ATOM, &form, &[(e, ATOM)])
}

/// The lines of the model in `archive`.
pub fn graph(archive: &mut Archive) -> Result<Graph, String> {
    let json = archive.graph()?;
    let bad = || format!("frugl cannot read its graph: {SAVE}");
    let module = json.get("graph_module").ok_or_else(bad)?;
    let (graph, signature) = (module.get("graph"), module.get("signature"));
    let (Some(graph), Some(signature)) = (graph, signature) else {
        return Err(bad());
    };
    let Some(Json::Obj(metas)) = graph.get("tensor_values") else {
        return Err(bad());
    };
    let mut w = Writer {
        archive,
        metas: metas.iter().map(|(n, m)| (&**n, m)).collect(),
        known: HashMap::new(),
        values: HashMap::new(),
        placed: Vec::new(),
        read: Vec::new(),
        g: Graph {
            tokens: String::new(),
            batch: [0; 2],
            lines: Vec::new(),
            params: Vec::new(),
            out: 0,
            functions: Vec::new(),
            notes: Vec::new(),
        },
    };
    w.inputs(items(signature.get("input_specs")))?;
    let ops = items(graph.get("nodes")).iter().map(Op::read);
    let mut ops: Vec<Op> = ops.collect::<Option<_>>().ok_or_else(bad)?;
    let out = w.logits(items(signature.get("output_specs")))?;
    in_place(&mut ops, out)?;
    w.fold(&ops)?;
    w.write(&ops, out)?;
    let last = ops.last().ok_or_else(bad)?;
    w.g.out = match w.full(last, out)?.expr.pieces[..] {
        [Piece::Line(n, _)] => n,
        _ => return Err("its logits do not depend on its tokens".into()),
    };
    w.g.drop_unused();
    Ok(w.g)
}

impl Graph {
    /// Leaves out the lines and the params that the logits do not need.
    fn drop_unused(&mut self) {
        let mut line = vec![None; self.lines.len()];
        let mut param = vec![None; self.params.len()];
        line[self.out] = Some(0);
        for i in (0..self.lines.len()).rev().filter(|&i| i <= self.out) {
            if line[i].is_some() {
                for p in &self.lines[i].expr.pieces {
                    match *p {
                        Piece::Line(n, _) => line[n] = Some(0),
                        Piece::Param(n) => param[n] = Some(0),
                        Piece::Text(_) => {}
                    }
                }
            }
        }
        for used in [&mut line, &mut param] {
            for (new, u) in used.iter_mut().flatten().enumerate() {
                *u = new;
            }
        }
        let mut at = 0..;
        self.lines.retain(|_| line[at.next().unwrap()].is_some());
        let mut at = 0..;
        self.params.retain(|_| param[at.next().unwrap()].is_some());
        let taken: HashSet<_> = self.params.iter().map(|p| p.name.clone()).collect();
        let mut free = (0..)
            .map(|k| format!("table_{k}"))
            .filter(|n| !taken.contains(n));
        for p in self.params.iter_mut().filter(|p| p.table.is_some()) {
            p.name = free.next().unwrap();
        }
        self.out = line[self.out].unwrap();
        for p in self.lines.iter_mut().flat_map(|l| &mut l.expr.pieces) {
            match p {
                Piece::Line(n, _) => *n = line[*n].unwrap(),
                Piece::Param(n) => *n = param[*n].unwrap(),
                Piece::Text(_) => {}
            }
        }
    }
}

impl<'j> Writer<'j> {
    fn meta(&self, name: &str) -> Result<(&'static str, Vec<usize>), String> {
        let m = self.metas.get(name).ok_or("it is missing in the graph")?;
        archive::meta(m)
    }

    fn inputs(&mut self, specs: &'j [Json]) -> Result<(), String> {
        for spec in specs {
            let Json::Obj(of) = spec else { continue };
            let Some((what, spec)) = of.first() else {
                continue;
            };
            let arg = spec.get("arg");
            let arg = arg.map(|a| a.get("as_tensor").unwrap_or(a));
            let arg = arg.and_then(|a| a.get("name"));
            let Some(arg) = arg.and_then(Json::as_str) else {
                continue; // An argument that is not a tensor is part of the graph.
            };
            let get = |k: &str| spec.get(k).and_then(Json::as_str);
            match &**what {
                "parameter" => {
                    let name = get("parameter_name").unwrap_or(arg);
                    let t = self.archive.tensor(name)?;
                    let (t, shape) = (t.clone(), t.shape.clone());
                    if name.contains(['{', '}', '"', '\\', '\n']) {
                        return Err(format!(
                            "its param `{name}` has a character that no tensor of a program can \
                             have. Rename the module"
                        ));
                    }
                    // Tied weights are one tensor.
                    let n = match self.placed.iter().position(|p| p.shares(&t)) {
                        Some(n) if self.placed[n] == t => n,
                        Some(n) => {
                            return Err(format!(
                                "its params `{}` and `{name}` share memory but are not the same \
                                 tensor. Make each a tensor of its own",
                                self.g.params[n].name
                            ));
                        }
                        None => {
                            self.g.params.push(Param {
                                name: name.into(),
                                shape: shape.clone(),
                                table: None,
                                trains: t.trains,
                            });
                            self.placed.push(t);
                            self.placed.len() - 1
                        }
                    };
                    self.values.insert(arg, param(n, shape));
                }
                "buffer" | "tensor_constant" => {
                    let name = get("buffer_name").or(get("tensor_constant_name"));
                    let t = self.archive.tensor(name.unwrap_or(arg))?;
                    let (shape, data) = (t.shape.clone(), self.archive.read(t, |v| v)?);
                    self.known.insert(arg, Array { shape, data });
                }
                "user_input" => {
                    let (kind, shape) = self.meta(arg)?;
                    let &[b, t] = &shape[..] else {
                        return Err(format!("its input `{arg}` has shape {shape:?}: {TOKENS}"));
                    };
                    if !matches!(kind, "i32" | "i64") || self.g.batch != [0; 2] {
                        return Err(format!("it also takes `{arg}` ({kind}): {TOKENS}"));
                    }
                    self.g.batch = [b, t];
                    self.g.tokens = arg.into();
                    let v = Value {
                        expr: text(ATOM, "idx"),
                        bare: shape.clone(),
                        shape,
                        kind: "i32",
                    };
                    self.values.insert(arg, v);
                }
                other => return Err(format!("it has an input of the kind `{other}`: {TOKENS}")),
            }
        }
        match self.g.batch {
            [0, 0] => Err(format!("it takes no tokens: {TOKENS}")),
            _ => Ok(()),
        }
    }

    /// The name of the output with a score for each token at each place.
    fn logits(&self, specs: &'j [Json]) -> Result<&'j str, String> {
        let name = |s: &'j Json| {
            let arg = s.get("user_output")?.get("arg")?;
            arg.get("as_tensor")?.get("name")?.as_str()
        };
        let [b, t] = self.g.batch;
        let fits = |n: &&str| {
            let meta = self.meta(n);
            meta.is_ok_and(|(_, s)| s.len() == 3 && s[..2] == [b, t])
        };
        let mut all = specs.iter().filter_map(name).filter(fits);
        match (all.next(), all.next()) {
            (Some(n), None) => Ok(n),
            (None, _) => Err(format!(
                "it gives no logits of shape [{b}, {t}, V] for its tokens [{b}, {t}]: {TOKENS}"
            )),
            _ => Err(format!(
                "it gives several outputs of shape [{b}, {t}, V]: {TOKENS}"
            )),
        }
    }

    /// Computes what depends on neither tokens nor params.
    fn fold(&mut self, ops: &[Op<'j>]) -> Result<(), String> {
        let mut last = HashMap::new();
        for (i, op) in ops.iter().enumerate() {
            op.reads().iter().for_each(|&r| {
                last.insert(r, i);
            });
        }
        for (i, op) in ops.iter().enumerate() {
            let made = matches!(
                op.name,
                "ones_like" | "zeros_like" | "full_like" | "new_ones" | "new_zeros" | "new_full"
            );
            let known = made || op.reads().iter().all(|r| self.known.contains_key(r));
            if !known || op.outs.is_empty() {
                continue;
            }
            for (k, &out) in op.outs.iter().enumerate() {
                let (kind, shape) = self.meta(out).map_err(|e| wrong(op, &e))?;
                if shape.iter().product::<usize>() > HUGE {
                    break;
                }
                let Some(mut a) = self.computed(op, k, &shape) else {
                    break;
                };
                match kind {
                    "f64" => {}
                    "f32" | "f16" | "bf16" => a = a.map(|v| v as f32 as f64),
                    "bool" => a = a.map(|v| (v != 0.0) as u8 as f64),
                    "i64" => {
                        a = a.map(f64::trunc);
                        if a.data.iter().any(|v| v.abs() > 2f64.powi(53)) {
                            return Err(wrong(op, "its whole numbers are too large for frugl"));
                        }
                    }
                    // Whole numbers start again at the other end.
                    _ => {
                        let (all, low) = match kind {
                            "u8" => (256.0, 0.0),
                            "i8" => (256.0, -128.0),
                            "i16" => (65536.0, -32768.0),
                            _ => (2f64.powi(32), -2f64.powi(31)),
                        };
                        a = a.map(|v| (v.trunc() - low).rem_euclid(all) + low);
                    }
                }
                if a.shape == shape && a.data.iter().all(|v| !v.is_nan()) {
                    self.known.insert(out, a);
                }
            }
            // The steps toward a mask of a long context take much memory. A
            // value without them is a mask, has an expression or is a table.
            if op.outs.iter().all(|o| self.known.contains_key(o)) {
                for r in op.reads() {
                    if last[r] == i && self.known.get(r).is_some_and(|a| a.data.len() > BIG) {
                        self.known.remove(r);
                    }
                }
            }
        }
        Ok(())
    }

    /// Output `k` of `op`, whose inputs are known.
    fn computed(&self, op: &Op, k: usize, shape: &[usize]) -> Option<Array> {
        // A number next to f32 values is rounded to f32.
        let short = op
            .reads()
            .iter()
            .any(|r| self.meta(r).is_ok_and(|m| m.0 == "f32"));
        let get = |name: &str| -> Option<Array> {
            let a = op.args.get(name)?;
            if let Some(v) = scalar(a) {
                return Some(Array::new(&[], |_| if short { v as f32 as f64 } else { v }));
            }
            self.known
                .get(a.get("as_tensor")?.get("name")?.as_str()?)
                .cloned()
        };
        let each = |f: &dyn Fn(f64, f64) -> f64| {
            let (a, b) = (get("self")?, get("other").or(get("exponent"))?);
            broadcast(&[&a.shape, &b.shape])?;
            Some(Array::new(shape, |at| f(a.get(at), b.get(at))))
        };
        let fill = |v: f64| Some(Array::new(shape, |_| v));
        let truth = |b: bool| b as u8 as f64;
        let alpha = op.number("alpha").unwrap_or(1.0);
        match op.name {
            "arange" => {
                let (from, step) = (op.number("start"), op.number("step"));
                let (from, step) = (from.unwrap_or(0.0), step.unwrap_or(1.0));
                Some(Array::new(shape, |at| from + at[0] as f64 * step))
            }
            "ones" | "ones_like" | "new_ones" => fill(1.0),
            "zeros" | "zeros_like" | "new_zeros" => fill(0.0),
            "full" | "full_like" | "new_full" => fill(op.number("fill_value")?),
            "scalar_tensor" => fill(op.number("s")?),
            "tril" | "triu" => {
                let (a, d) = (get("self")?, op.int("diagonal").unwrap_or(0));
                let low = op.name == "tril";
                Some(Array::new(shape, |at| {
                    let up = at[at.len() - 1] as i64 - at[at.len() - 2] as i64;
                    if if low { up <= d } else { up >= d } {
                        a.get(at)
                    } else {
                        0.0
                    }
                }))
            }
            "view" | "reshape" | "_unsafe_view" | "unsqueeze" | "squeeze" | "flatten" | "clone"
            | "alias" | "detach" | "contiguous" | "to" | "type_as" | "lift_fresh_copy" => {
                let a = get("self").or(get("input"))?;
                (a.data.len() == shape.iter().product()).then(|| Array {
                    shape: shape.to_vec(),
                    data: a.data,
                })
            }
            "expand" | "expand_as" => {
                let a = get("self")?;
                Some(Array::new(shape, |at| a.get(at)))
            }
            "transpose" | "permute" | "t" | "numpy_T" | "mT" => {
                let (a, p) = (get("self")?, order(op, shape.len()).ok()?);
                Some(Array::new(shape, |at| {
                    let mut from = at.to_vec();
                    p.iter().zip(at).for_each(|(&p, &i)| from[p] = i);
                    a.get(&from)
                }))
            }
            "slice" | "select" | "split" | "split_with_sizes" | "chunk" | "unbind" => {
                let a = get("self")?;
                let (d, from, _) = part(op, k, &a.shape).ok()?;
                let whole = shape.len() == a.shape.len();
                Some(Array::new(shape, |at| {
                    let mut at = at.to_vec();
                    match whole {
                        true => at[d] += from,
                        false => at.insert(d, from),
                    }
                    a.get(&at)
                }))
            }
            "cat" => {
                let list = items(op.args.get("tensors")?.get("as_tensors"));
                let known = |t: &Json| self.known.get(t.get("name")?.as_str()?);
                let parts: Option<Vec<_>> = list.iter().map(known).collect();
                let d = op.axis("dim", 0, shape.len()).ok()?;
                Some(fold::concat(&parts?, d, shape))
            }
            "index" => {
                let a = get("self")?;
                let list = items(op.args.get("indices")?.get("as_tensors"));
                let known = |t: &Json| self.known.get(t.get("name")?.as_str()?);
                let by = list.iter().map(known).collect::<Option<Vec<_>>>()?;
                if by.len() != a.shape.len() {
                    return None;
                }
                Some(Array::new(shape, |at| {
                    let place = by.iter().zip(&a.shape).map(|(b, &d)| {
                        let i = b.get(at) as i64;
                        if i < 0 {
                            (i + d as i64) as usize
                        } else {
                            i as usize
                        }
                    });
                    a.get(&place.collect::<Vec<_>>())
                }))
            }
            "diff" | "cumsum" => {
                let mut a = get("self")?;
                let d = op.axis("dim", -1, shape.len()).ok()?;
                if op.name == "cumsum" {
                    let n: usize = shape[d + 1..].iter().product();
                    for i in 0..a.data.len() {
                        if !(i / n).is_multiple_of(shape[d]) {
                            a.data[i] += a.data[i - n];
                        }
                    }
                    return Some(a);
                }
                if op.int("n").unwrap_or(1) != 1 || op.args.contains_key("append") {
                    return None;
                }
                if let Some(p) = get("prepend") {
                    let mut joined = a.shape.clone();
                    joined[d] += p.shape[d];
                    a = fold::concat(&[&p, &a], d, &joined);
                }
                Some(Array::new(shape, |at| {
                    let mut next = at.to_vec();
                    next[d] += 1;
                    a.get(&next) - a.get(at)
                }))
            }
            "repeat_interleave" => {
                let (a, n) = (get("self")?, op.int("repeats")? as usize);
                op.args.get("dim")?;
                let d = op.axis("dim", 0, shape.len()).ok()?;
                Some(Array::new(shape, |at| {
                    let mut at = at.to_vec();
                    at[d] /= n;
                    a.get(&at)
                }))
            }
            "where" | "masked_fill" => {
                let (c, a, b) = match op.name {
                    "where" => (get("condition")?, get("self")?, get("other")?),
                    _ => (get("mask")?, get("value")?, get("self")?),
                };
                let pick = |at: &[usize]| {
                    if c.get(at) != 0.0 {
                        a.get(at)
                    } else {
                        b.get(at)
                    }
                };
                Some(Array::new(shape, pick))
            }
            "clamp" => {
                let (lo, hi) = (op.number("min"), op.number("max"));
                let tensor = |v: Option<f64>, name| v.is_none() && op.args.contains_key(name);
                if tensor(lo, "min") || tensor(hi, "max") {
                    return None;
                }
                let (lo, hi) = (lo.unwrap_or(f64::MIN), hi.unwrap_or(f64::MAX));
                Some(get("self")?.map(|v| v.max(lo).min(hi)))
            }
            "add" => each(&|a, b| a + alpha * b),
            "sub" => each(&|a, b| a - alpha * b),
            "rsub" => each(&|a, b| b - alpha * a),
            "mul" => each(&|a, b| a * b),
            "div" if !op.args.contains_key("rounding_mode") => each(&|a, b| a / b),
            "floor_divide"
                if !op
                    .outs
                    .iter()
                    .any(|o| self.meta(o).is_ok_and(|m| m.0.contains('f'))) =>
            {
                each(&|a, b| (a / b).floor())
            }
            "relu" => get("self").map(|a| a.map(|v| v.max(0.0))),
            "pow" => each(&f64::powf),
            "eq" => each(&|a, b| truth(a == b)),
            "ne" => each(&|a, b| truth(a != b)),
            "lt" => each(&|a, b| truth(a < b)),
            "le" => each(&|a, b| truth(a <= b)),
            "gt" => each(&|a, b| truth(a > b)),
            "ge" => each(&|a, b| truth(a >= b)),
            "maximum" => each(&f64::max),
            "minimum" => each(&f64::min),
            "logical_and" => each(&|a, b| truth(a != 0.0 && b != 0.0)),
            "logical_or" => each(&|a, b| truth(a != 0.0 || b != 0.0)),
            // Of masks. The values of integers are not 0 and 1.
            "__and__" | "bitwise_and" | "__or__" | "bitwise_or" | "bitwise_not" => {
                for name in op.reads() {
                    if self.meta(name).ok()?.0 != "bool" {
                        return None;
                    }
                }
                match op.name {
                    "bitwise_not" => Some(get("self")?.map(|v| 1.0 - v)),
                    "__and__" | "bitwise_and" => each(&f64::min),
                    _ => each(&f64::max),
                }
            }
            "logical_not" => Some(get("self")?.map(|v| truth(v == 0.0))),
            "neg" => Some(get("self")?.map(|v| -v)),
            "abs" => Some(get("self")?.map(f64::abs)),
            "exp" => Some(get("self")?.map(f64::exp)),
            "tanh" => Some(get("self")?.map(f64::tanh)),
            "sigmoid" => Some(get("self")?.map(|v| 1.0 / (1.0 + (-v).exp()))),
            "silu" => Some(get("self")?.map(|v| v / (1.0 + (-v).exp()))),
            "log" => Some(get("self")?.map(f64::ln)),
            "sqrt" => Some(get("self")?.map(f64::sqrt)),
            "rsqrt" => Some(get("self")?.map(|v| 1.0 / v.sqrt())),
            "reciprocal" => Some(get("self")?.map(|v| 1.0 / v)),
            "sin" => Some(get("self")?.map(f64::sin)),
            "cos" => Some(get("self")?.map(f64::cos)),
            _ => None,
        }
    }

    /// Writes the ops that `out` needs.
    fn write(&mut self, ops: &[Op<'j>], out: &'j str) -> Result<(), String> {
        // From the last op to the first: what is needed. A mask or a table
        // that has a short name needs no other op.
        let mut need = HashSet::from([out]);
        for op in ops.iter().rev() {
            if op.outs.iter().any(|o| need.contains(o) && !self.named(o)) {
                need.extend(op.reads());
            }
        }
        for op in ops {
            if !op.outs.iter().any(|o| need.contains(o) && !self.named(o)) {
                continue;
            }
            match self.op(op) {
                Ok(all) => {
                    for (&name, v) in op.outs.iter().zip(all) {
                        self.values.insert(name, v);
                    }
                }
                // Known values can always go into a table.
                Err(_) if op.outs.iter().all(|o| self.known.contains_key(o)) => {}
                Err(e) => return Err(wrong(op, &e)),
            }
        }
        Ok(())
    }

    /// Whether `name` is known and needs no line of its own.
    fn named(&self, name: &str) -> bool {
        let known = self.known.get(name);
        let bool = self.meta(name).is_ok_and(|m| m.0 == "bool");
        known.is_some_and(|a| a.expression().is_some() || mask(a, bool).is_some())
    }

    /// The value `name` for an op that broadcasts.
    fn value(&mut self, name: &str) -> Result<Value, String> {
        let bool = self.meta(name).is_ok_and(|m| m.0 == "bool");
        if let Some(a) = self.known.get(name)
            && !bool
            && let Some(e) = a.expression()
        {
            let n = a.data.len();
            let binds = if e.contains(" * exp(") { PRODUCT } else { ATOM };
            let mut v = Value {
                expr: text(binds, e),
                shape: a.shape.clone(),
                bare: a.shape.clone(),
                kind: "f32",
            };
            match a.same() {
                Some(_) => v.bare = Vec::new(),
                None if a.shape != [n] => {
                    let form = format!("{{}}.reshape({})", dims(&a.shape));
                    v.expr = join(ATOM, &form, &[(&v.expr, ATOM)]);
                }
                None => {}
            }
            return Ok(v);
        }
        if let Some(v) = self.values.get(name) {
            return Ok(v.clone());
        }
        self.table(name)
    }

    /// The known value `name` as a param that does not train.
    fn table(&mut self, name: &str) -> Result<Value, String> {
        let a = self.known.get(name);
        let a = a.ok_or_else(|| format!("`{name}` is missing in the graph"))?;
        let (kind, _) = self.meta(name)?;
        let same = |p: &Param| p.table.as_ref() == Some(a);
        let n = match self.g.params.iter().position(same) {
            Some(n) => n,
            None => {
                self.g.params.push(Param {
                    name: String::new(), // Named once it is known which ones stay.
                    shape: a.shape.clone(),
                    table: Some(a.clone()),
                    trains: false,
                });
                self.g.params.len() - 1
            }
        };
        let mut v = param(n, self.g.params[n].shape.clone());
        if kind == "bool" {
            v.expr = join(SUM, "({} != 0.0)", &[(&v.expr, ATOM)]);
            v.expr.binds = ATOM;
            v.kind = "bool";
        }
        Ok(v)
    }

    /// The tensor that argument `name` gives.
    fn tensor(&self, op: &Op<'j>, name: &str) -> Result<&'j str, String> {
        let arg = op.args.get(name).and_then(|a| a.get("as_tensor"));
        let arg = arg.and_then(|t| t.get("name")).and_then(Json::as_str);
        arg.ok_or_else(|| format!("frugl does not know it without a tensor `{name}`"))
    }

    /// Argument `name`, a tensor or a number, for an op that broadcasts.
    fn arg(&mut self, op: &Op<'j>, name: &str) -> Result<Value, String> {
        let v = match op.args.get(name).and_then(|a| scalar(a)) {
            Some(v) => Value {
                expr: text(if v < 0.0 { MINUS } else { ATOM }, number(v)),
                shape: Vec::new(),
                bare: Vec::new(),
                kind: "f32",
            },
            None => self.value(self.tensor(op, name)?)?,
        };
        self.read.push(v.bare.clone());
        Ok(v)
    }

    /// As [`Self::arg`], as floats to compute with.
    fn float(&mut self, op: &Op<'j>, name: &str) -> Result<Value, String> {
        let mut v = self.arg(op, name)?;
        match v.kind {
            "bool" => v.expr = join(ATOM, "({} as f32)", &[(&v.expr, ATOM)]),
            "i32" => {
                return Err(
                    "it computes with whole numbers that come from the tokens. frugl only \
                     compares them and reads tables with them"
                        .into(),
                );
            }
            _ => {}
        }
        v.kind = "f32";
        Ok(v)
    }

    /// Argument `name` with every element, for an op that does not broadcast.
    fn whole(&mut self, op: &Op<'j>, name: &str) -> Result<Value, String> {
        let name = self.tensor(op, name)?;
        self.full(op, name)
    }

    fn full(&mut self, op: &Op<'j>, name: &str) -> Result<Value, String> {
        let mut v = self.value(name)?;
        if v.bare == v.shape {
            return Ok(v);
        }
        if self.known.contains_key(name) {
            return self.table(name);
        }
        if v.bare.len() < v.shape.len() {
            let mut long = vec![1; v.shape.len() - v.bare.len()];
            long.extend(&v.bare);
            let e = join(
                ATOM,
                &format!("{{}}.reshape({})", dims(&long)),
                &[(&v.expr, ATOM)],
            );
            v = self.line(op, "expand", e, &long, v.kind).with(v.shape);
        }
        for d in 0..v.shape.len() {
            let n = v.shape[d];
            if v.bare[d] == n {
                continue;
            }
            let mut next = v.bare.clone();
            next[d] = n;
            let e = if n <= 8 {
                let form = format!("concat({}axis = {d})", "{}, ".repeat(n));
                join(ATOM, &form, &vec![(&v.expr, SUM); n])
            } else if v.kind == "f32" {
                let mut ones = vec![1; v.bare.len()];
                ones[d] = n;
                let form = format!("{{}} + 0.0 * arange({n}).reshape({})", dims(&ones));
                join(SUM, &form, &[(&v.expr, SUM)])
            } else {
                return Err(format!("it repeats a {} tensor {n} times", v.kind));
            };
            v = self.line(op, "expand", e, &next, v.kind).with(v.shape);
        }
        Ok(v)
    }

    /// A new line with the value `expr`.
    fn line(
        &mut self,
        op: &Op,
        name: &str,
        expr: Expr,
        shape: &[usize],
        kind: &'static str,
    ) -> Value {
        self.g.lines.push(Line {
            expr,
            shape: shape.to_vec(),
            op: name.trim_matches('_').into(),
            module: op.module.clone(),
            variable: op.variable.clone(),
        });
        Value {
            expr: Expr {
                binds: ATOM,
                pieces: vec![Piece::Line(self.g.lines.len() - 1, SUM)],
            },
            shape: shape.to_vec(),
            bare: shape.to_vec(),
            kind,
        }
    }

    /// The name in the model of the param that argument `name` is.
    fn param_of(&self, op: &Op<'j>, name: &str) -> String {
        let value = self.tensor(op, name).ok().and_then(|n| self.values.get(n));
        match value.map(|v| &v.expr.pieces[..]) {
            Some(&[Piece::Param(n)]) => self.g.params[n].name.clone(),
            _ => "the table".into(),
        }
    }

    fn call(&mut self, function: &'static str) {
        if !self.g.functions.contains(&function) {
            self.g.functions.push(function);
        }
    }

    /// Attention scores `x` with the later places hidden.
    fn hide(x: &Expr, window: usize, t: usize) -> Expr {
        match window < t {
            true => join(
                ATOM,
                &format!("causal_mask({{}}, window = {window})"),
                &[(x, SUM)],
            ),
            false => join(ATOM, "causal_mask({})", &[(x, SUM)]),
        }
    }

    /// The window of the mask of argument `name` if that is causal and of the
    /// kind `of`.
    fn window(&self, op: &Op<'j>, name: &str, of: fn(usize) -> Mask) -> Option<usize> {
        let name = self.tensor(op, name).ok()?;
        let (kind, _) = self.meta(name).ok()?;
        let found = mask(self.known.get(name)?, kind == "bool")?;
        let (Mask::Shows(w) | Mask::Hides(w) | Mask::Adds(w)) = found;
        (found == of(w)).then_some(w)
    }

    /// The values that `op` gives.
    fn op(&mut self, op: &Op<'j>) -> Result<Vec<Value>, String> {
        if op.outs.is_empty() {
            return Ok(Vec::new());
        }
        let (out_kind, shape) = self.meta(op.outs[0])?;
        let known = self.known.contains_key(op.outs[0]);
        if matches!(out_kind, "u8" | "i8" | "i16" | "i32") && (known || out_kind != "i32") {
            return Err("it makes whole numbers that start again at the other end".into());
        }
        let mut kind = match out_kind {
            "bool" => "bool",
            "u8" | "i8" | "i16" | "i32" | "i64" => "i32",
            _ => "f32",
        };
        // Known numbers are floats in the program.
        if known && kind == "i32" {
            kind = "f32";
        }
        let rank = shape.len();
        self.read.clear();
        let expr = match op.name {
            // The same values.
            "clone" | "alias" | "contiguous" | "lift_fresh_copy" => {
                return Ok(vec![
                    self.value(self.tensor(op, "self").or(self.tensor(op, "input"))?)?,
                ]);
            }
            "dropout" => {
                if op.flag("train") && op.number("p") != Some(0.0) {
                    return Err("call `model.eval()` before you export the model".into());
                }
                return Ok(vec![self.arg(op, "input")?]);
            }
            "to" | "type_as" => {
                let mut v = self.arg(op, "self")?;
                if let Some(new) = self.known.get(op.outs[0]) {
                    // Known numbers are floats in the program.
                    let old = self.known.get(self.tensor(op, "self")?);
                    if old.is_none_or(|old| old.data != new.data) {
                        return Err("it changes values".into());
                    }
                    kind = if kind == "bool" { "bool" } else { "f32" };
                }
                if v.kind == kind {
                    return Ok(vec![v]);
                }
                v.expr = match (kind, v.kind) {
                    ("bool", "i32") => join(ATOM, "({} != 0)", &[(&v.expr, SUM)]),
                    ("bool", _) => join(ATOM, "({} != 0.0)", &[(&v.expr, SUM)]),
                    _ => join(ATOM, &format!("({{}} as {kind})"), &[(&v.expr, ATOM)]),
                };
                v.kind = kind;
                return Ok(vec![v]);
            }
            "expand" | "expand_as" => {
                let v = self.arg(op, "self")?;
                return Ok(vec![v.with(shape)]);
            }
            "view" | "reshape" | "_unsafe_view" | "unsqueeze" | "squeeze" | "flatten"
            | "unflatten" => {
                let v = self.whole(op, "self")?;
                if v.shape == shape {
                    return Ok(vec![v]);
                }
                join(
                    ATOM,
                    &format!("{{}}.reshape({})", dims(&shape)),
                    &[(&v.expr, ATOM)],
                )
            }
            "permute" | "t" if rank < 2 => return Ok(vec![self.arg(op, "self")?]),
            "transpose" | "permute" | "t" | "numpy_T" | "mT" => {
                permuted(&self.whole(op, "self")?.expr, &order(op, rank)?)
            }
            "slice" | "select" | "split" | "split_with_sizes" | "chunk" | "unbind" => {
                let v = self.whole(op, "self")?;
                if let Some(step) = op.int("step").filter(|&s| s > 1) {
                    // Every second place is one column of rows of two.
                    let (step, d) = (step as usize, op.axis("dim", 0, rank)?);
                    let from = op.int("start").unwrap_or(0);
                    let to_end = op.number("end").is_none_or(|e| e >= v.shape[d] as f64);
                    if v.shape[d] % step != 0 || !(0..step as i64).contains(&from) || !to_end {
                        return Err(
                            "frugl slices with a step only all of an axis that the step \
                                    divides"
                                .into(),
                        );
                    }
                    let mut two = v.shape.clone();
                    two[d] /= step;
                    two.insert(d + 1, step);
                    let form = format!(
                        "{{}}.reshape({})[{}{from}]",
                        dims(&two),
                        ":, ".repeat(d + 1)
                    );
                    let e = join(ATOM, &form, &[(&v.expr, ATOM)]);
                    return Ok(vec![self.line(op, op.name, e, &shape, v.kind)]);
                }
                let mut all = Vec::new();
                for (k, name) in op.outs.iter().enumerate() {
                    let (_, shape) = self.meta(name)?;
                    let (d, from, n) = part(op, k, &v.shape)?;
                    if shape == v.shape {
                        all.push(v.clone());
                        continue;
                    }
                    let place = match shape.len() == v.shape.len() {
                        true => format!("{from}:{}", from + n),
                        false => from.to_string(),
                    };
                    let form = format!("{{}}[{}{place}]", ":, ".repeat(d));
                    let e = join(ATOM, &form, &[(&v.expr, ATOM)]);
                    all.push(self.line(op, op.name, e, &shape, v.kind));
                }
                return Ok(all);
            }
            "cat" | "stack" => {
                let d = op.axis("dim", 0, rank)?;
                let mut parts = Vec::new();
                let tensors = items(op.args.get("tensors").and_then(|a| a.get("as_tensors")));
                for t in tensors {
                    let name = t.get("name").and_then(Json::as_str).unwrap_or("");
                    let mut v = self.full(op, name)?;
                    if kind == "i32" && self.known.contains_key(name) {
                        v.expr = join(ATOM, "({} as i32)", &[(&v.expr, ATOM)]);
                        v.kind = "i32";
                    }
                    if v.kind != kind {
                        return Err("it joins tensors of different types. Call `.float()` on \
                                    each first"
                            .into());
                    }
                    if tensors.len() == 1 && op.name == "cat" {
                        return Ok(vec![v]);
                    }
                    if op.name == "stack" {
                        let mut one = shape.clone();
                        one[d] = 1;
                        let form = format!("{{}}.reshape({})", dims(&one));
                        v.expr = join(ATOM, &form, &[(&v.expr, ATOM)]);
                    }
                    parts.push(v.expr);
                }
                let form = format!("concat({}axis = {d})", "{}, ".repeat(parts.len()));
                join(
                    ATOM,
                    &form,
                    &parts.iter().map(|e| (e, SUM)).collect::<Vec<_>>(),
                )
            }
            "embedding" => {
                if op.flag("scale_grad_by_freq") {
                    return Err("frugl does not scale a gradient by `scale_grad_by_freq`".into());
                }
                let w = self.whole(op, "weight")?;
                if let Some(k) = op.number("padding_idx").filter(|&k| k >= 0.0) {
                    let name = self.param_of(op, "weight");
                    let note = format!(
                        "PyTorch leaves row {k} of `{name}` as it is, its `padding_idx`. Here it trains."
                    );
                    if !self.g.notes.contains(&note) {
                        self.g.notes.push(note);
                    }
                }
                let by = self.tensor(op, "indices")?;
                match self.known.get(by) {
                    Some(a) => {
                        // Every row has the same places.
                        let (from, n) = (a.data[0], *a.shape.last().unwrap_or(&1));
                        let places = a.data.iter().enumerate();
                        if !places.into_iter().all(|(i, &v)| v == from + (i % n) as f64) {
                            return Err("frugl reads a table at places that follow each \
                                        other or at tokens"
                                .into());
                        }
                        let form = match a.shape.len() {
                            0 => format!("{{}}[{from}]"),
                            _ => format!("{{}}[{from}:{}]", from as usize + n),
                        };
                        let e = join(ATOM, &form, &[(&w.expr, ATOM)]);
                        if a.shape.len() < 2 {
                            e
                        } else {
                            let mut bare = vec![1; rank - 2];
                            bare.extend(&shape[rank - 2..]);
                            let form = format!("{{}}.reshape({})", dims(&bare));
                            let e = join(ATOM, &form, &[(&e, ATOM)]);
                            return Ok(vec![self.line(op, op.name, e, &bare, "f32").with(shape)]);
                        }
                    }
                    None => {
                        let by = self.full(op, by)?;
                        join(ATOM, "{}[{}]", &[(&w.expr, ATOM), (&by.expr, SUM)])
                    }
                }
            }
            "linear" => {
                let (x, w) = (self.whole(op, "input")?, self.whole(op, "weight")?);
                if x.shape.len() < 2 {
                    return Err(
                        "frugl multiplies matrices: give a vector an axis of size 1 with \
                                `unsqueeze`"
                            .into(),
                    );
                }
                let e = join(PRODUCT, "{} @ {}.T", &[(&x.expr, PRODUCT), (&w.expr, ATOM)]);
                self.plus(op, e, "bias")?
            }
            "addmm" => {
                if [op.number("alpha"), op.number("beta")]
                    .iter()
                    .any(|v| v.is_some_and(|v| v != 1.0))
                {
                    return Err("frugl knows it only without `alpha` and `beta`".into());
                }
                let (a, b) = (self.whole(op, "mat1")?, self.whole(op, "mat2")?);
                let e = join(PRODUCT, "{} @ {}", &[(&a.expr, PRODUCT), (&b.expr, MINUS)]);
                self.plus(op, e, "self")?
            }
            "matmul" | "mm" | "bmm" => {
                let second = if op.name == "matmul" { "other" } else { "mat2" };
                let (a, b) = (self.whole(op, "self")?, self.whole(op, second)?);
                if a.shape.len() < 2 || b.shape.len() < 2 {
                    return Err(
                        "frugl multiplies matrices: give a vector an axis of size 1 with \
                                `unsqueeze`"
                            .into(),
                    );
                }
                join(PRODUCT, "{} @ {}", &[(&a.expr, PRODUCT), (&b.expr, MINUS)])
            }
            "einsum" => self.einsum(op)?,
            "add" | "sub" | "rsub" | "mul" | "div" => {
                if op.args.contains_key("rounding_mode") {
                    return Err("frugl has no division that rounds".into());
                }
                let (mut a, mut b) = (self.float(op, "self")?, self.float(op, "other")?);
                if op.name == "add" {
                    for (x, m) in [(&a, "other"), (&b, "self")] {
                        if let Some(w) = self.window(op, m, Mask::Adds)
                            && x.bare == shape
                            && op.number("alpha").is_none()
                        {
                            let e = Self::hide(&x.expr, w, shape[rank - 1]);
                            return Ok(vec![
                                self.line(op, "masked", e, &x.bare, "f32").with(shape),
                            ]);
                        }
                    }
                }
                if let Some(alpha) = op.number("alpha").filter(|&a| a != 1.0) {
                    let of = if op.name == "rsub" { &mut a } else { &mut b };
                    let e = text(if alpha < 0.0 { MINUS } else { ATOM }, number(alpha));
                    of.expr = join(PRODUCT, "{} * {}", &[(&e, MINUS), (&of.expr, MINUS)]);
                }
                if kind == "bool" {
                    return Err("it adds or multiplies masks. Use `|` or `&`".into());
                }
                let (binds, sign, right) = match op.name {
                    "add" => (SUM, "+", PRODUCT),
                    "mul" => (PRODUCT, "*", MINUS),
                    "div" => (PRODUCT, "/", MINUS),
                    _ => (SUM, "-", PRODUCT),
                };
                if op.name == "rsub" {
                    std::mem::swap(&mut a, &mut b);
                }
                let one = text(ATOM, "1.0");
                if (sign == "*" || sign == "/") && b.expr == one && a.bare == shape {
                    return Ok(vec![a]);
                }
                join(
                    binds,
                    &format!("{{}} {sign} {{}}"),
                    &[(&a.expr, binds), (&b.expr, right)],
                )
            }
            "pow" => {
                let x = self.float(op, "self")?;
                let n = op
                    .number("exponent")
                    .ok_or("frugl raises to a number, not to a tensor")?;
                match n {
                    2.0 => join(PRODUCT, "{} * {}", &[(&x.expr, PRODUCT), (&x.expr, MINUS)]),
                    0.5 => join(ATOM, "sqrt({})", &[(&x.expr, SUM)]),
                    n if n < 0.0 => join(
                        POWER,
                        &format!("{{}} ** ({})", number(n)),
                        &[(&x.expr, ATOM)],
                    ),
                    n => join(POWER, &format!("{{}} ** {}", number(n)), &[(&x.expr, ATOM)]),
                }
            }
            "neg" => join(MINUS, "-{}", &[(&self.float(op, "self")?.expr, ATOM)]),
            "exp" | "log" | "sqrt" | "rsqrt" | "tanh" | "abs" | "sin" | "cos" => join(
                ATOM,
                &format!("{}({{}})", op.name),
                &[(&self.float(op, "self")?.expr, SUM)],
            ),
            "reciprocal" => join(ATOM, "recip({})", &[(&self.float(op, "self")?.expr, SUM)]),
            "relu" => {
                self.call(RELU);
                join(ATOM, "relu({})", &[(&self.float(op, "self")?.expr, SUM)])
            }
            "sigmoid" | "silu" | "gelu" => {
                if (self.known.get(self.tensor(op, "self")?)).is_some_and(|a| a.same().is_some()) {
                    return Err(
                        "frugl takes it of no plain number. Write the result instead".into(),
                    );
                }
                let tanh = op.args.get("approximate").and_then(|a| a.get("as_string"));
                let tanh = tanh.and_then(Json::as_str) == Some("tanh");
                let name = match op.name {
                    "gelu" if tanh => "gelu({})", // A part that comes with frugl.
                    "gelu" => {
                        self.call(GELU);
                        "gelu_exact({})"
                    }
                    "silu" => {
                        self.call(SILU);
                        "silu({})"
                    }
                    _ => {
                        self.call(SIGMOID);
                        "sigmoid({})"
                    }
                };
                join(ATOM, name, &[(&self.float(op, "self")?.expr, SUM)])
            }
            "clamp" | "clamp_min" | "clamp_max" => {
                let mut e = self.float(op, "self")?.expr;
                for (f, code, limit) in [("at_least", AT_LEAST, "min"), ("at_most", AT_MOST, "max")]
                {
                    if op.args.contains_key(limit) {
                        let v = op
                            .number(limit)
                            .ok_or("frugl clamps to numbers, not to tensors")?;
                        self.call(code);
                        e = join(ATOM, &format!("{f}({{}}, {})", number(v)), &[(&e, SUM)]);
                    }
                }
                e
            }
            "maximum" | "minimum" => {
                let (a, b) = (self.float(op, "self")?, self.float(op, "other")?);
                if kind == "bool" {
                    return Err("frugl takes it of floats. Use `|` or `&` for masks".into());
                }
                let form = format!("{}({{}}, {{}})", &op.name[..3]);
                join(ATOM, &form, &[(&a.expr, SUM), (&b.expr, SUM)])
            }
            "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
                let (a, mut b) = (self.arg(op, "self")?, self.arg(op, "other")?);
                match (a.kind, b.kind, op.number("other")) {
                    ("i32", _, Some(v)) if v.fract() == 0.0 => b.expr = text(ATOM, format!("{v}")),
                    ("i32", ..) => return Err("frugl compares tokens with whole numbers".into()),
                    (a, b, _) if a == b => {}
                    _ => return Err("it compares tensors of different types".into()),
                }
                let sign = match op.name {
                    "eq" => "==",
                    "ne" => "!=",
                    "lt" => "<",
                    "le" => "<=",
                    "gt" => ">",
                    _ => ">=",
                };
                let form = format!("({{}} {sign} {{}})");
                join(ATOM, &form, &[(&a.expr, SUM), (&b.expr, SUM)])
            }
            "where" | "masked_fill" => {
                let (c, a, b) = match op.name {
                    "where" => ("condition", "self", "other"),
                    _ => ("mask", "value", "self"),
                };
                // PyTorch cuts a fraction that it puts into whole numbers.
                if known && !matches!(out_kind, "f64" | "f32" | "f16" | "bf16") {
                    return Err("it makes whole numbers".into());
                }
                // Scores with minus infinity at the later places.
                for (of, x, fill) in [
                    (Mask::Hides as fn(usize) -> Mask, b, a),
                    (Mask::Shows, a, b),
                ] {
                    if let Some(w) = self.window(op, c, of) {
                        let low = match op.number(fill) {
                            Some(v) => Some(v),
                            None => {
                                (self.tensor(op, fill).ok()).and_then(|n| self.known.get(n)?.same())
                            }
                        };
                        let whole = |x| Some(self.meta(self.tensor(op, x).ok()?).ok()?.1 == shape);
                        if low.is_some_and(|v| v <= LOWEST) && whole(x) == Some(true) {
                            let x = self.whole(op, x)?;
                            let e = Self::hide(&x.expr, w, shape[rank - 1]);
                            return Ok(vec![
                                self.line(op, "masked", e, &x.bare, "f32").with(shape),
                            ]);
                        }
                    }
                }
                let (c, a, b) = (self.arg(op, c)?, self.float(op, a)?, self.float(op, b)?);
                kind = "f32";
                if c.kind != "bool" {
                    return Err("its condition is no mask of true and false".into());
                }
                join(
                    ATOM,
                    "where({}, {}, {})",
                    &[(&c.expr, SUM), (&a.expr, SUM), (&b.expr, SUM)],
                )
            }
            "softmax" | "log_softmax" => {
                let x = self.whole(op, "self")?;
                if op.axis("dim", -1, rank)? + 1 != rank {
                    return Err(
                        "frugl takes the softmax of the last axis: transpose the tensor \
                                before and after it"
                            .into(),
                    );
                }
                match op.name {
                    "softmax" => join(ATOM, "softmax({}, -1)", &[(&x.expr, SUM)]),
                    _ => {
                        self.call(LOG_SOFTMAX);
                        join(ATOM, "log_softmax({})", &[(&x.expr, SUM)])
                    }
                }
            }
            "sum" | "mean" | "amax" | "amin" => {
                let x = self.whole(op, "self")?;
                if x.kind != "f32" {
                    return Err("frugl reduces floats. Call `.float()` on the tensor first".into());
                }
                let n = x.shape.len();
                let mut axes = match op.ints("dim") {
                    Some(d) => d.iter().map(|&k| axis(k, n)).collect::<Result<_, _>>()?,
                    None => Vec::new(),
                };
                axes.sort();
                if op.name.starts_with('a') && axes.len() != 1 {
                    return Err(
                        "frugl takes it over one axis. Join the axes with `flatten` first".into(),
                    );
                }
                let (f, keep) = (op.name.trim_start_matches('a'), op.flag("keepdim"));
                let mut e = x.expr;
                // From the last axis on, so that the places of the others stay.
                for &d in axes.iter().rev() {
                    let d = if d + 1 == n {
                        "-1".into()
                    } else {
                        d.to_string()
                    };
                    let keep = if keep { ", keep" } else { "" };
                    e = join(ATOM, &format!("{f}({{}}, axis = {d}{keep})"), &[(&e, SUM)]);
                }
                match axes.is_empty() {
                    true if keep => return Err("name the axes in `dim` with `keepdim`".into()),
                    true => join(ATOM, &format!("{f}({{}})"), &[(&e, SUM)]),
                    false => e,
                }
            }
            "layer_norm" | "rms_norm" => {
                let x = self.whole(op, "input")?;
                if op.ints("normalized_shape").is_none_or(|s| s.len() != 1) {
                    return Err("frugl writes a norm over the last axis only".into());
                }
                let (f, eps) = match op.name {
                    "layer_norm" => (LAYER_NORM, 1e-5),
                    _ => (RMS_NORM, f32::EPSILON as f64),
                };
                self.call(f);
                let eps = number(op.number("eps").unwrap_or(eps));
                let mut e = join(
                    ATOM,
                    &format!("{}({{}}, {eps})", op.name),
                    &[(&x.expr, SUM)],
                );
                if op.args.contains_key("weight") {
                    let w = self.whole(op, "weight")?;
                    e = join(PRODUCT, "{} * {}", &[(&e, PRODUCT), (&w.expr, MINUS)]);
                }
                self.plus(op, e, "bias")?
            }
            "scaled_dot_product_attention" => {
                if op.number("dropout_p").is_some_and(|p| p != 0.0) {
                    return Err("call `model.eval()` before you export the model".into());
                }
                let q = self.whole(op, "query")?;
                let (k, v) = (self.whole(op, "key")?, self.whole(op, "value")?);
                let (t, s) = (q.shape[q.shape.len() - 2], k.shape[k.shape.len() - 2]);
                let scale = match op.number("scale") {
                    Some(s) => number(s),
                    None => format!("(1.0 / sqrt({}.0))", q.shape[q.shape.len() - 1]),
                };
                let form = format!("{{}} @ {{}}.T * {scale}");
                let e = join(PRODUCT, &form, &[(&q.expr, PRODUCT), (&k.expr, ATOM)]);
                let hidden = match op.args.contains_key("attn_mask") {
                    true => (self.window(op, "attn_mask", Mask::Shows))
                        .or_else(|| self.window(op, "attn_mask", Mask::Adds)),
                    false => op.flag("is_causal").then_some(t),
                };
                let e = if let Some(w) = hidden.filter(|_| t == s) {
                    Self::hide(&e, w, t)
                } else if op.flag("is_causal") {
                    return Err(
                        "frugl hides later places where queries and keys are as many".into(),
                    );
                } else if op.args.contains_key("attn_mask") {
                    let m = self.arg(op, "attn_mask")?;
                    match m.kind {
                        // A row that sees nothing gets 0 and not NaN.
                        "bool" => {
                            let e = join(
                                ATOM,
                                "softmax(where({}, {}, log(0.0)), -1)",
                                &[(&m.expr, SUM), (&e, SUM)],
                            );
                            return Ok(vec![self.line(
                                op,
                                op.name,
                                join(
                                    PRODUCT,
                                    "where({}, {}, 0.0) @ {}",
                                    &[(&m.expr, SUM), (&e, SUM), (&v.expr, MINUS)],
                                ),
                                &shape,
                                kind,
                            )]);
                        }
                        _ => join(SUM, "{} + {}", &[(&e, SUM), (&m.expr, PRODUCT)]),
                    }
                } else {
                    e
                };
                join(
                    PRODUCT,
                    "softmax({}, -1) @ {}",
                    &[(&e, SUM), (&v.expr, MINUS)],
                )
            }
            _ => return Err("frugl does not know it".into()),
        };
        let broadcasts = BROADCASTS.contains(&op.name);
        let read: Vec<_> = self.read.iter().map(|s| &s[..]).collect();
        let bare = broadcast(&read)
            .filter(|_| broadcasts)
            .unwrap_or_else(|| shape.clone());
        Ok(vec![self.line(op, op.name, expr, &bare, kind).with(shape)])
    }

    /// `e` plus the tensor of argument `name`, if there is one.
    fn plus(&mut self, op: &Op<'j>, e: Expr, name: &str) -> Result<Expr, String> {
        Ok(match op.args.contains_key(name) {
            true => join(
                SUM,
                "{} + {}",
                &[(&e, SUM), (&self.arg(op, name)?.expr, PRODUCT)],
            ),
            false => e,
        })
    }

    /// An `einsum` of two tensors as a matrix product.
    fn einsum(&mut self, op: &Op<'j>) -> Result<Expr, String> {
        let form = op.args.get("equation").and_then(|a| a.get("as_string"));
        let form = form.and_then(Json::as_str).unwrap_or("").replace(' ', "");
        let list = items(op.args.get("tensors").and_then(|a| a.get("as_tensors")));
        let sides = form
            .split_once("->")
            .and_then(|(i, o)| Some((i.split_once(',')?, o)));
        let no = || {
            format!("frugl writes an einsum of two tensors such as `bij,bjk->bik`, not `{form}`")
        };
        let (Some(((a, b), out)), [ta, tb]) = (sides, list) else {
            return Err(no());
        };
        let once = |s: &str| {
            s.bytes()
                .all(|c| c.is_ascii_alphabetic() && s.matches(c as char).count() == 1)
        };
        if ![a, b, out].iter().all(|s| once(s)) {
            return Err(no());
        }
        let name = |t: &'j Json| t.get("name").and_then(Json::as_str).unwrap_or("");
        let (x, y) = (self.full(op, name(ta))?, self.full(op, name(tb))?);
        let mut sizes: HashMap<char, usize> = b.chars().zip(y.shape.iter().copied()).collect();
        for (c, n) in a.chars().zip(x.shape.iter().copied()) {
            if sizes.insert(c, n).is_some_and(|old| old != n) {
                return Err(format!("the axes `{c}` of `{form}` have different sizes"));
            }
        }
        let pick =
            |s: &str, f: &dyn Fn(char) -> bool| s.chars().filter(|&c| f(c)).collect::<String>();
        let both = pick(a, &|c| b.contains(c) && out.contains(c));
        let gone = pick(a, &|c| b.contains(c) && !out.contains(c));
        let left = pick(a, &|c| !b.contains(c));
        let right = pick(b, &|c| !a.contains(c));
        if !left.chars().chain(right.chars()).all(|c| out.contains(c))
            || out.len() != both.len() + left.len() + right.len()
        {
            return Err(no());
        }
        let size = |s: &str| s.chars().map(|c| sizes[&c]).collect::<Vec<_>>();
        let one = |s: &str| size(s).iter().product::<usize>();
        // Puts the axes of `from` in the order of `to` and joins the last ones.
        let moved = |e: &Expr, from: &str, to: String, shape: Option<Vec<usize>>| {
            let order: Vec<_> = to.chars().map(|c| from.find(c).unwrap()).collect();
            let mut e = e.clone();
            if order.iter().enumerate().any(|(i, &k)| i != k) {
                e = permuted(&e, &order);
            }
            match shape {
                Some(s) => join(ATOM, &format!("{{}}.reshape({})", dims(&s)), &[(&e, ATOM)]),
                None => e,
            }
        };
        let join_to = |l: &str, r: &str| {
            let simple = l.len() == 1 && r.len() == 1;
            (!simple).then(|| [size(&both), vec![one(l), one(r)]].concat())
        };
        let x = moved(
            &x.expr,
            a,
            format!("{both}{left}{gone}"),
            join_to(&left, &gone),
        );
        let y = moved(
            &y.expr,
            b,
            format!("{both}{gone}{right}"),
            join_to(&gone, &right),
        );
        let mut e = join(PRODUCT, "{} @ {}", &[(&x, PRODUCT), (&y, MINUS)]);
        let made = format!("{both}{left}{right}");
        if left.len() != 1 || right.len() != 1 {
            e = join(
                ATOM,
                &format!("{{}}.reshape({})", dims(&size(&made))),
                &[(&e, ATOM)],
            );
        }
        Ok(moved(&e, &made, out.into(), None))
    }
}

impl Value {
    /// The value broadcast to `shape`.
    fn with(mut self, shape: Vec<usize>) -> Value {
        self.shape = shape;
        self
    }
}

fn param(n: usize, shape: Vec<usize>) -> Value {
    Value {
        expr: Expr {
            binds: ATOM,
            pieces: vec![Piece::Param(n)],
        },
        bare: shape.clone(),
        shape,
        kind: "f32",
    }
}

/// What a model that `frugl new` reads looks like.
const TOKENS: &str = "frugl reads a model that takes one tensor of tokens [B, T] and gives \
                      logits [B, T, V]. Wrap yours in a module that does";

/// The error for `op`.
fn wrong(op: &Op, why: &str) -> String {
    format!("the op `{}`{}: {why}", op.name, op.place)
}

/// Scores below this are as good as minus infinity in a softmax.
const LOWEST: f64 = -3e38;

/// A mask that lets each place see itself and up to so many places in all.
#[derive(PartialEq)]
enum Mask {
    /// True where the place is seen.
    Shows(usize),
    Hides(usize),
    /// 0 where it is seen and minus infinity elsewhere.
    Adds(usize),
}

fn mask(a: &Array, bool: bool) -> Option<Mask> {
    let (zero, one, low) = (|v| v == 0.0, |v| v == 1.0, |v| v <= LOWEST);
    match bool {
        true => {
            (a.causal(one, zero).map(Mask::Shows)).or_else(|| a.causal(zero, one).map(Mask::Hides))
        }
        false => a.causal(zero, low).map(Mask::Adds),
    }
}

/// The axes of the input in the order of the output, for an op that moves
/// axes of a tensor with `rank` of them.
fn order(op: &Op, rank: usize) -> Result<Vec<usize>, String> {
    let mut p: Vec<_> = (0..rank).collect();
    match op.name {
        "permute" => {
            let dims = op.ints("dims").ok_or("it has no `dims`")?;
            return dims.iter().map(|&d| axis(d, rank)).collect();
        }
        "transpose" => p.swap(op.axis("dim0", 0, rank)?, op.axis("dim1", 1, rank)?),
        "mT" => p.swap(rank - 2, rank - 1),
        _ => p.reverse(),
    }
    Ok(p)
}

/// The axis, the start and the length of part `k` of a tensor of `shape`, for
/// an op that takes parts.
fn part(op: &Op, k: usize, shape: &[usize]) -> Result<(usize, usize, usize), String> {
    let d = op.axis("dim", 0, shape.len())?;
    let n = shape[d];
    let place = |v: i64| (if v < 0 { v + n as i64 } else { v }).clamp(0, n as i64) as usize;
    Ok(match op.name {
        "slice" => {
            if op.int("step").unwrap_or(1) != 1 {
                return Err("it slices with a step".into());
            }
            let from = place(op.int("start").unwrap_or(0));
            // An end of 2^63 - 1 is the end of the axis.
            let to = op
                .number("end")
                .map_or(n, |v| place(v.min(n as f64) as i64));
            (d, from, to.saturating_sub(from))
        }
        "select" => (d, place(op.int("index").ok_or("it has no `index`")?), 1),
        "unbind" => (d, k, 1),
        "split_with_sizes" => {
            let sizes = op.ints("split_sizes").ok_or("it has no `split_sizes`")?;
            let from: i64 = sizes[..k].iter().sum();
            (d, from as usize, sizes[k] as usize)
        }
        _ => {
            let size = match op.name {
                "chunk" => n.div_ceil(op.int("chunks").unwrap_or(1).max(1) as usize),
                _ => op.int("split_size").ok_or("it has no `split_size`")? as usize,
            };
            (d, k * size, size.min(n - (k * size).min(n)))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python leaves out the code of a function that is in no file.
    #[test]
    fn an_error_shows_the_code_of_its_own_line() {
        let node = |trace: &str| {
            let text =
                r#"{"target": "torch.ops.aten.elu.default", "metadata": {"stack_trace": "TRACE"}}"#;
            let j = Json::parse(text.replace("TRACE", trace).as_bytes()).unwrap();
            let op = Op::read(&j).unwrap();
            (op.place, op.variable)
        };
        let run = r#"File \"<string>\", line 3, in <lambda>\n"#;
        let own = r#"File \"my.py\", line 7, in forward\n    y = elu(x)\n"#;
        let torch = r#"File \"/x/torch/nn/functional.py\", line 9, in elu\n    return f(x)\n"#;
        let at = |s: &str| (format!(", line 7 of my.py: `{s}`"), "y".to_string());
        assert_eq!(node(&[run, own, torch].concat()), at("y = elu(x)"));
        assert_eq!(node(&[own, run].concat()).0, ", line 3 of <string>");
    }
}
