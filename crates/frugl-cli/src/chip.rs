//! `frugl build FILE.frugl --target c -o DIR`: the model that predicts as one
//! C file and its header, for a microcontroller.
//!
//! The weights are constants, 8 or 4 bits each where a kernel can read them
//! so, and every other value has a planned place in one static buffer. So the
//! memory is known here and a budget that is too small is refused before
//! anyone buys a chip. The file calls no math library: `sin`, `cos`, `log` and
//! powers of numbers that are known here become tables in flash.

use crate::options::parse_budget;
use crate::program::program_dir;
use frugl_codegen_c::c_ident;
use frugl_codegen_c::chip::{self, Chip};
use frugl_front::{Module, Number, line_col, numbers, with_numbers};
use frugl_interp::{Env, Tensor, eval_graph, quantize};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, InputInfo, Node, NodeId, Op, Output, ParamInfo, ParamSource,
    QBLOCK, TensorType, UnaryOp,
};
use frugl_plan::{Plan, prepare, quantizable, store_params};
use frugl_sched::{BufKind, KernelProgram, Target};
use frugl_train::{RunOptions, Trainer, Weights};
use std::path::Path;

/// `frugl build` of the program `m` at `path`, with the text `src`, for a chip.
pub fn command(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let (mut out, mut load, mut budget, mut weights) = (None, None, None, DType::Q8);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a directory")?)),
            "--load" => {
                load = Some(Path::new(rest.next().ok_or("--load needs a file")?).to_path_buf())
            }
            "--budget" => {
                let size = parse_budget(a, rest.next());
                budget = size.map_err(|_| "--budget needs a size, such as 256KB")?
            }
            "--weights" => {
                weights = match rest.next().map(String::as_str) {
                    Some("q8") => DType::Q8,
                    Some("q4") => DType::Q4,
                    Some("f32") => DType::F32,
                    _ => return Err("--weights needs q8, q4 or f32 with --target c".into()),
                }
            }
            "--target" => _ = rest.next(),
            _ => return Err(format!("`{a}` does not go with --target c")),
        }
    }
    let out = out.ok_or("build needs -o DIR")?;
    let at = |e: String| format!("{path}: {e}");
    let model = Model::new(src, m, None, weights).map_err(at)?;
    let ram = model.ram();
    if let Some(budget) = budget.filter(|&b| ram > b) {
        return Err(at(too_large(src, &model, weights, budget)));
    }
    let from = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let load = load.or_else(|| Some(program_dir(path).join(from?)));
    if load.is_none() {
        println!("no --load FILE: the model gets the weights that training starts from");
    }
    let params = model.weights(load.as_deref()).map_err(at)?;
    let chars = match &load {
        Some(file) if model.writes => frugl_train::characters(file)?,
        _ => None,
    };
    let stem = Path::new(path).file_stem().and_then(|s| s.to_str());
    let name = c_ident(stem.unwrap_or("model"));
    if chip::HEADERS.contains(&&*name) {
        return Err(at(format!(
            "its C needs the header {name}.h of the compiler: give the program another name"
        )));
    }
    let p = &model.program;
    let made = chip::source(&Chip {
        name: &name,
        program: p,
        layout: &model.plan.layout,
        weights: &params,
        output: p.outputs[0].1,
        by_value: model.writes,
        chars: chars.as_ref().map_or(&[], |v| &v.chars),
    });
    std::fs::create_dir_all(out).map_err(|e| crate::file_error(out, &e))?;
    for (file, text) in &made.files {
        let p = out.join(file);
        frugl_train::write_bytes(&p, text.as_bytes())?;
        println!("{}", p.display());
    }
    println!(
        "{} bytes of RAM in one static buffer, {} bytes of weights in flash",
        made.ram, made.flash
    );
    Ok(())
}

/// A planned model that predicts one row, or the next token of a text.
struct Model {
    trainer: Trainer,
    program: KernelProgram,
    plan: Plan,
    inputs: Vec<InputInfo>,
    /// The values of the tables that stand for math on known numbers.
    tables: Vec<(String, Vec<f32>)>,
    /// Whether it reads one token at a time and keeps the text before it.
    writes: bool,
}

impl Model {
    /// Plans the model of the program `m` with the text `src`, of which one
    /// number may be `changed`, and its weights stored in `weights` where they
    /// can be.
    fn new(
        src: &str,
        m: &Module,
        changed: Option<(&Number, i64)>,
        weights: DType,
    ) -> Result<Model, String> {
        let train = m.train.as_ref().ok_or("no train block")?;
        let writes = train.columns.is_empty();
        let one;
        let m = match writes {
            true => m,
            false => {
                one = one_row(src, m, changed)?;
                &one
            }
        };
        let mut m = m.clone();
        let mut trainer = Trainer::for_plan(&m, Weights::F32)?;
        let mut tables = Vec::new();
        m.graph = m.graph.eval_mode();
        fold(&mut m.graph, &mut tables)?;
        let mut g = if writes {
            trainer.set_kv(&m, 1, DType::F16)?;
            let kv = trainer.kv.as_ref();
            let kv = kv.map_err(|e| {
                format!(
                    "the model cannot write one token at a time: {e}. One that predicts \
                     something else than text reads its data with `columns(\"train.safetensors\")`"
                )
            })?;
            let mut g = kv.step.clone();
            g.outputs.retain(|o| o.name == "logits");
            g
        } else {
            let node = predicted(&m.graph)?;
            let name = "predicted".into();
            Graph {
                outputs: vec![Output { name, node }],
                ..m.graph
            }
        };
        sensor_bytes(&mut g);
        count_once(&mut g);
        prune(&mut g);
        check(src, &g)?;
        let whole = quantizable(&g, false);
        let filters = filters(&g);
        let g = store_params(&g, |p| match whole[p] || filters[p] {
            true => weights,
            false => DType::F32,
        });
        let (program, _, plan) = prepare(&g, Target::Chip).map_err(|e| e.to_string())?;
        Ok(Model {
            trainer,
            program,
            plan,
            inputs: g.inputs,
            tables,
            writes,
        })
    }

    /// How many values a call gives.
    fn gives(&self) -> usize {
        self.program.buffer(self.program.outputs[0].1).elems
    }

    /// The bytes of its static buffer.
    fn ram(&self) -> u64 {
        chip::ram(&self.program, &self.plan.layout)
    }

    /// The bytes of each param as the chip stores it, from the file `load` or
    /// as training starts.
    fn weights(&self, load: Option<&Path>) -> Result<Vec<Vec<u8>>, String> {
        let t = &self.trainer;
        let from = match load {
            Some(file) => {
                let params = t.open_from(file)?;
                if let Some(line) = crate::train::missing_line(t, &params) {
                    println!("{line}");
                }
                Some(params.read()?)
            }
            None => None,
        };
        let env = t.start_env::<f32>(RunOptions {
            from,
            ..Default::default()
        })?;
        let p = &self.program;
        let params =
            (p.persistent.iter().map(|&b| p.buffer(b))).filter(|b| b.kind == BufKind::Param);
        params
            .map(|b| {
                let table = self.tables.iter().find(|t| t.0 == b.name).map(|t| &t.1);
                let values = table.or_else(|| {
                    let i = t.step.params.iter().position(|p| p.name == b.name)?;
                    Some(&env.params[i].as_ref()?.data)
                });
                let x = values.ok_or_else(|| format!("no weights for `{}`", b.name))?;
                Ok(match b.dtype {
                    DType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    d => quantize(d, x),
                })
            })
            .collect()
    }
}

/// The program `src` with one row in a batch: the `const` line that says how
/// many rows a batch has is then 1. Its module is `m`, in which one number may
/// be `changed`.
fn one_row(src: &str, m: &Module, changed: Option<(&Number, i64)>) -> Result<Module, String> {
    let rows = m.graph.inputs.first().map(|i| i.ty.shape[0]);
    let rows = rows.ok_or("the loss reads no column of the batch")?;
    if rows == 1 {
        return Ok(m.clone());
    }
    let mut first = None;
    for n in numbers(src).iter().filter(|n| n.value == rows as i64) {
        let values: Vec<_> = changed.into_iter().chain([(n, 1)]).collect();
        let Some(one) = with_numbers(src, &values) else {
            continue;
        };
        if first.is_none() {
            first = Some(probe(m)?);
        }
        if first == probe(&one).ok() {
            return Ok(one);
        }
    }
    Err(format!(
        "--target c predicts one row at a time: write the {rows} rows of a batch as \
         `const B = {rows};`, use `B` in the types for nothing else and compute each row from \
         itself alone"
    ))
}

/// The bits of what `m` predicts for the first row of a batch, with made-up
/// weights. The same model with another batch gives the same.
fn probe(m: &Module) -> Result<Vec<u32>, String> {
    let mut g = m.graph.eval_mode();
    let node = predicted(&g)?;
    let name = "predicted".into();
    g.outputs = vec![Output { name, node }];
    prune(&mut g);
    // Each value depends only on its place in the param or in the row.
    let made = |ty: &TensorType, from: usize| {
        let values = (0..ty.elems()).map(|i| {
            let x = ((from * 31 + i + 1) as u32).wrapping_mul(0x9E37_79B9) >> 16;
            match ty.dtype {
                DType::F32 => x as f32 / 65536.0 - 0.5,
                _ => 0.0,
            }
        });
        Tensor::new(ty.shape.clone(), values.collect())
    };
    let mut env = Env::<f32>::new(&g, 0);
    let named = (g.params.iter().map(|p| (&p.name, &p.ty)))
        .chain(g.inputs.iter().map(|i| (&i.name, &i.ty)));
    for (k, (name, ty)) in named.enumerate() {
        env.set(&g, name, made(ty, k)).map_err(|e| e.0)?;
    }
    let y = eval_graph(&g, &mut env).map_err(|e| e.0)?.remove(0);
    let rows = m.graph.inputs[0].ty.shape[0];
    if y.shape.first() != Some(&rows) {
        return Err("the model gives no value for each row".into());
    }
    Ok(y.data[..y.data.len() / rows]
        .iter()
        .map(|v| v.to_bits())
        .collect())
}

/// The value that the loss of `g` compares with a column: the logits of a
/// `cross_entropy` or what the model gives before a column is subtracted.
fn predicted(g: &Graph) -> Result<NodeId, String> {
    let logits = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::SoftmaxXent { .. }));
    let node = match logits {
        Some(n) => Some(n.args[0]),
        None => compared(g),
    };
    let node = node.ok_or(
        "the loss compares no prediction with a column: write one such as \
         `loss mean((forward(model, batch.x) - batch.y) ** 2);`",
    )?;
    // Nothing else that the model makes of its inputs may reach the loss.
    let read = &reach(g, None)[node.index()].1;
    let past = reach(g, Some(node));
    let mut needed = vec![false; g.nodes.len()];
    (g.outputs.iter()).for_each(|o| needed[o.node.index()] = true);
    for i in (0..g.nodes.len()).rev().filter(|&i| i != node.index()) {
        if needed[i] {
            (g.nodes[i].args.iter()).for_each(|a| needed[a.index()] = true);
        }
    }
    let other = |((params, inputs), needed): (&(bool, Vec<u32>), &bool)| {
        *needed && *params && inputs.iter().any(|i| read.contains(i))
    };
    if past.iter().zip(&needed).any(other) {
        return Err(
            "the loss reads more than one value that the model predicts: \
                    let it give all of them in one array and compare that with one column"
                .into(),
        );
    }
    Ok(node)
}

/// For each node of `g` whether it depends on a param and the inputs that it
/// depends on. The node `known` counts as one that depends on nothing.
fn reach(g: &Graph, known: Option<NodeId>) -> Vec<(bool, Vec<u32>)> {
    let mut reach: Vec<(bool, Vec<u32>)> = Vec::with_capacity(g.nodes.len());
    for (k, n) in g.nodes.iter().enumerate() {
        let mut r = match n.op {
            Op::Param(_) => (true, Vec::new()),
            Op::Input(i) => (false, vec![i]),
            _ => (false, Vec::new()),
        };
        if known.is_none_or(|n| n.index() != k) {
            for a in &n.args {
                let (params, inputs) = &reach[a.index()];
                r.0 |= params;
                let new: Vec<u32> = inputs
                    .iter()
                    .copied()
                    .filter(|i| !r.1.contains(i))
                    .collect();
                r.1.extend(new);
            }
        }
        reach.push(r);
    }
    reach
}

/// What a loss without `cross_entropy` subtracts from a column, or a column
/// from it.
fn compared(g: &Graph) -> Option<NodeId> {
    let reach = reach(g, None);
    // The function that first computes with both is the model.
    let both = |(n, r): (&Node, &(bool, Vec<u32>))| {
        (r.0 && !r.1.is_empty()).then(|| call(&n.origin.scope).to_string())
    };
    let model = g.nodes.iter().zip(&reach).find_map(both)?;
    for n in &g.nodes {
        if let (Op::Binary(BinaryOp::Sub), [a, b]) = (&n.op, &n.args[..])
            && (model.is_empty() || model != call(&n.origin.scope))
        {
            for (x, y) in [(a, b), (b, a)] {
                let ((made, from), (other, column)) = (&reach[x.index()], &reach[y.index()]);
                let apart = column.iter().all(|i| !from.contains(i));
                if *made && !from.is_empty() && !other && !column.is_empty() && apart {
                    return Some(*x);
                }
            }
        }
    }
    None
}

/// The function that the train block calls, in the scope of a node.
fn call(scope: &str) -> &str {
    scope.split('/').nth(1).unwrap_or("")
}

/// Removes the nodes, params, inputs and scalars that no output and no update
/// of `g` needs.
fn prune(g: &mut Graph) {
    let mut needed = vec![false; g.nodes.len()];
    let roots = g.outputs.iter().map(|o| o.node);
    for n in roots.chain(g.updates.iter().map(|u| u.value)) {
        needed[n.index()] = true;
    }
    for i in (0..g.nodes.len()).rev() {
        if needed[i] {
            g.nodes[i]
                .args
                .iter()
                .for_each(|a| needed[a.index()] = true);
        }
    }
    let read = |leaf: &dyn Fn(&Op) -> Option<u32>, n: usize| {
        let mut read = vec![false; n];
        let ops = g.nodes.iter().zip(&needed).filter(|(_, needed)| **needed);
        ops.filter_map(|(n, _)| leaf(&n.op))
            .for_each(|i| read[i as usize] = true);
        read
    };
    let params = read(
        &|op| match op {
            Op::Param(i) => Some(*i),
            _ => None,
        },
        g.params.len(),
    );
    let inputs = read(
        &|op| match op {
            Op::Input(i) => Some(*i),
            _ => None,
        },
        g.inputs.len(),
    );
    let scalars = read(
        &|op| match op {
            Op::Scalar(i) => Some(*i),
            _ => None,
        },
        g.scalars.len(),
    );
    let places = |kept: &[bool]| -> Vec<u32> {
        let mut n = 0;
        let place = |&k: &bool| {
            n += k as u32;
            n.wrapping_sub(1)
        };
        kept.iter().map(place).collect()
    };
    let nodes = places(&needed);
    let (at_param, at_input, at_scalar) = (places(&params), places(&inputs), places(&scalars));
    let at = |n: NodeId| NodeId(nodes[n.index()]);
    let mut i = 0;
    g.nodes.retain(|_| {
        i += 1;
        needed[i - 1]
    });
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(|a| *a = at(*a));
        match &mut n.op {
            Op::Param(p) => *p = at_param[*p as usize],
            Op::Input(p) => *p = at_input[*p as usize],
            Op::Scalar(p) => *p = at_scalar[*p as usize],
            _ => {}
        }
    }
    g.outputs.iter_mut().for_each(|o| o.node = at(o.node));
    g.updates.iter_mut().for_each(|u| u.value = at(u.value));
    keep(&mut g.params, &params);
    keep(&mut g.inputs, &inputs);
    keep(&mut g.scalars, &scalars);
}

/// Keeps the items of `all` that `kept` marks.
fn keep<T>(all: &mut Vec<T>, kept: &[bool]) {
    let mut kept = kept.iter();
    all.retain(|_| *kept.next().expect("a mark for each item"));
}

/// Whether each param of `g` is only read as the filters of convolutions and
/// has whole blocks of values. A loop reads such a param as it is stored.
fn filters(g: &Graph) -> Vec<bool> {
    let whole = |p: &ParamInfo| p.ty.dtype == DType::F32 && p.ty.elems().is_multiple_of(QBLOCK);
    let mut ok: Vec<bool> = g.params.iter().map(whole).collect();
    for n in &g.nodes {
        for (k, a) in n.args.iter().enumerate() {
            if let Op::Param(p) = g.node(*a).op {
                ok[p as usize] &= matches!(n.op, Op::Conv2d { .. }) && k == 1;
            }
        }
    }
    ok
}

/// An input that the model only reads as whole numbers of 8 bits, such as
/// `batch.x as i8`, takes a byte for each value.
fn sensor_bytes(g: &mut Graph) {
    let mut bytes = vec![true; g.inputs.len()];
    for n in &g.nodes {
        for a in &n.args {
            if let Op::Input(i) = g.node(*a).op {
                bytes[i as usize] &= n.op == Op::Cast && n.ty.dtype == DType::I8;
            }
        }
    }
    let of = |n: &Node| match n.op {
        Op::Input(i) => bytes[i as usize],
        _ => false,
    };
    let casts: Vec<Option<NodeId>> = (g.nodes.iter())
        .map(|n| n.args.first().copied().filter(|a| of(g.node(*a))))
        .collect();
    for n in &mut g.nodes {
        if of(n) {
            n.ty = n.ty.with_dtype(DType::I8);
        }
        for a in &mut n.args {
            *a = casts[a.index()].unwrap_or(*a);
        }
    }
    for (i, _) in g.inputs.iter_mut().zip(&bytes).filter(|(_, b)| **b) {
        i.ty = i.ty.with_dtype(DType::I8);
    }
}

/// Makes the numbers `0..n` along the last axis of a larger shape a copy of
/// one row of them. The mask of a KV cache compares them with the position,
/// and a chip has no room for a row for each head.
fn count_once(g: &mut Graph) {
    let mut map: Vec<NodeId> = Vec::with_capacity(g.nodes.len());
    let mut nodes: Vec<Node> = Vec::with_capacity(g.nodes.len());
    for mut n in std::mem::take(&mut g.nodes) {
        n.args.iter_mut().for_each(|a| *a = map[a.index()]);
        if let Op::Iota { axis } = n.op
            && axis > 0
            && axis + 1 == n.ty.rank()
        {
            nodes.push(Node {
                op: Op::Iota { axis: 0 },
                args: Vec::new(),
                ty: TensorType::new(n.ty.dtype, vec![n.ty.shape[axis]]),
                origin: n.origin.clone(),
            });
            n.op = Op::Broadcast;
            n.args = vec![NodeId(nodes.len() as u32 - 1)];
        }
        nodes.push(n);
        map.push(NodeId(nodes.len() as u32 - 1));
    }
    g.nodes = nodes;
    (g.outputs.iter_mut()).for_each(|o| o.node = map[o.node.index()]);
    (g.updates.iter_mut()).for_each(|u| u.value = map[u.value.index()]);
}

/// Whether `op` calls a function of a math library, whose last bit differs
/// between machines.
fn library(g: &Graph, n: &Node) -> bool {
    match n.op {
        Op::Unary(u) => matches!(u, UnaryOp::Log | UnaryOp::Sin | UnaryOp::Cos),
        Op::Binary(BinaryOp::Pow) => {
            let mut power = g.node(n.args[1]);
            while let Op::Broadcast | Op::Reshape = power.op {
                power = g.node(power.args[0]);
            }
            !matches!(power.op, Op::Const(p) if [2.0, 1.0, -1.0].contains(&p))
        }
        _ => false,
    }
}

/// Turns each value of `g` that takes a function of a math library but no
/// param and no input into a param, whose values go to `tables`.
fn fold(g: &mut Graph, tables: &mut Vec<(String, Vec<f32>)>) -> Result<(), String> {
    // For each node whether it is known before the run, and whether it takes
    // such a function.
    let mut known: Vec<(bool, bool)> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let args = || n.args.iter().map(|a| known[a.index()]);
        let before = n.op.leaf().is_none() && args().all(|k| k.0);
        known.push((before, library(g, n) || args().any(|k| k.1)));
    }
    let mut found: Vec<NodeId> = Vec::new();
    for n in g
        .nodes
        .iter()
        .zip(&known)
        .filter(|(_, k)| !k.0)
        .map(|(n, _)| n)
    {
        let mut next = n.args.clone();
        while let Some(a) = next.pop() {
            let copies = matches!(
                g.node(a).op,
                Op::Broadcast | Op::Reshape | Op::Permute(_) | Op::Slice { .. }
            );
            if known[a.index()] != (true, true) || found.contains(&a) {
                continue;
            }
            // The table is of the value before it is copied along an axis or
            // compared.
            match copies || g.ty(a).dtype != DType::F32 {
                true => next.extend(&g.node(a).args),
                false => found.push(a),
            }
        }
    }
    let nodes = g.nodes.clone();
    for a in found {
        let mut one = Graph {
            nodes: nodes.clone(),
            outputs: vec![Output {
                name: "table".into(),
                node: a,
            }],
            ..Graph::default()
        };
        // The leaves of the other nodes are declared in `g`.
        one.nodes.truncate(a.index() + 1);
        prune(&mut one);
        let values = eval_graph(&one, &mut Env::<f32>::new(&one, 0)).map_err(|e| e.0)?;
        let name = format!("table.{}", tables.len());
        tables.push((
            name.clone(),
            values.into_iter().next().expect("the output").data,
        ));
        let ty = g.ty(a).clone();
        g.params.push(ParamInfo {
            name,
            ty,
            source: ParamSource::Init(Init::Zeros),
            exact: true,
        });
        g.nodes[a.index()].op = Op::Param(g.params.len() as u32 - 1);
        g.nodes[a.index()].args.clear();
    }
    Ok(())
}

/// Fails if a chip cannot run `g` with the same bits as the interpreter.
fn check(src: &str, g: &Graph) -> Result<(), String> {
    let line = |n: &Node| {
        let at = n.origin.span.filter(|s| s.file == 0);
        at.map_or(String::new(), |s| {
            format!("line {}: ", line_col(src, s.lo as usize).0)
        })
    };
    if let Some(n) = g.nodes.iter().find(|n| library(g, n)) {
        let (what, instead) = match n.op {
            Op::Unary(u) => (u.name(), "`tanh` or a table in a param"),
            _ => ("**", "`x * x` or `sqrt(x)`"),
        };
        return Err(format!(
            "{}--target c has no `{what}` of a value that the model computes: write {instead}",
            line(n)
        ));
    }
    let text = |name: &str| ["idx", "pos"].contains(&name);
    let writes = !g.states.is_empty();
    if let Some(i) = g.inputs.iter().find(|i| writes && !text(&i.name)) {
        return Err(format!(
            "--target c does not support `batch.{}` in a model that writes text",
            i.name
        ));
    }
    if let Some(s) = g.scalars.first() {
        return Err(format!("--target c has no scalar `{}`", s.name));
    }
    Ok(())
}

/// Says that `model` needs more than `budget` bytes, what takes them and
/// which line to change.
fn too_large(src: &str, model: &Model, weights: DType, budget: u64) -> String {
    let p = &model.program;
    let mut largest: Vec<(String, u64)> = (model.plan.liveness.peak(p).live.iter())
        .map(|&b| p.buffer(b))
        .map(|b| match b.origin.span.filter(|s| s.file == 0) {
            Some(s) if b.kind == BufKind::Temp => (
                format!("a value of line {}", line_col(src, s.lo as usize).0),
                b.bytes(),
            ),
            _ => (format!("`{}`", b.name), b.bytes()),
        })
        .collect();
    let states = (p.persistent.iter().map(|&b| p.buffer(b))).filter(|b| b.kind == BufKind::State);
    match states.map(|b| b.bytes()).sum() {
        0 => {}
        text => largest.push(("the text so far".into(), text)),
    }
    largest.sort_by_key(|(_, bytes)| std::cmp::Reverse(*bytes));
    let largest: Vec<String> = (largest.iter().take(3))
        .map(|(name, bytes)| format!("{name} takes {bytes}"))
        .collect();
    let mut e = format!(
        "the model needs {} bytes of RAM and the budget is {budget}: {}",
        model.ram(),
        largest.join(", ")
    );
    // Of the changes that make it fit, the one that keeps the most weights.
    let numbers = numbers(src);
    let smaller = numbers.iter().flat_map(|n| {
        let halves = std::iter::successors(Some(n.value / 2), |v| Some(v / 2));
        let fits = |v: i64| {
            let m = with_numbers(src, &[(n, v)])?;
            let small = Model::new(src, &m, Some((n, v)), weights).ok()?;
            let same = small.inputs == model.inputs && small.gives() == model.gives();
            let same = same && small.ram() <= budget;
            same.then_some((
                n,
                v,
                m.graph.params.iter().map(|p| p.ty.elems()).sum::<usize>(),
            ))
        };
        halves.take_while(|&v| v > 0).find_map(fits)
    });
    let best = smaller.max_by_key(|&(n, v, weights)| (weights, v - n.value));
    match best {
        Some((n, v, _)) => {
            e += &format!(
                ". It fits with `const {} = {v};` in line {} instead of {}. Then train it again",
                n.name, n.line, n.value
            )
        }
        None => e += ". Make several of its `const` lines smaller and train it again",
    }
    e
}
