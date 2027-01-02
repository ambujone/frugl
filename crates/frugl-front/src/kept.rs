//! What a `train` block keeps from step to step: the `state` and `update`
//! clauses.

use crate::ast::*;
use crate::check::init;
use crate::diag::{Diagnostic, Span};
use crate::lower::{Binding, Copied, Lowerer, Val, Which};
use crate::train::{params_matching, valid};
use frugl_ir::{DType, Graph, Init, Node, NodeId, Op, Persistent, TensorType};
use std::collections::HashMap;

type R<T> = Result<T, Diagnostic>;

fn err<T>(span: Span, msg: impl Into<String>) -> R<T> {
    Err(Diagnostic::new(span, msg))
}

/// The middle of the name of a state that only carries a value from the first
/// graph of a step to the one after the update.
pub const KEEP: &str = ".keep.";

/// The state that holds the copy of param `param` in `copy`. No name in a
/// program has a dot.
fn copied(copy: &str, param: &str) -> String {
    format!("{copy}.{param}")
}

/// Declares the states of `t` in `lw`, whose model is `models[m]`, and binds
/// their names.
pub(crate) fn declare(lw: &mut Lowerer, t: &TrainDecl, m: usize) -> R<()> {
    let decl = lw.cx.models[m].decl;
    let names: Vec<&Ident> = decl.params.iter().map(|p| &p.name).collect();
    let mut seen: Vec<&Ident> = Vec::new();
    for c in &t.clauses {
        let ClauseKind::State(k) = &c.kind else {
            continue;
        };
        let name = &k.name.name;
        if let Some(first) = seen.iter().find(|n| n.name == *name) {
            return Err(
                Diagnostic::new(k.name.span, format!("there are two states `{name}`"))
                    .with_note(Some(first.span), "first given here"),
            );
        }
        let taken = match name == "batch" {
            true => Some("the data of the step".to_string()),
            false if names.iter().any(|p| p.name == *name) => {
                Some(format!("a param of `{}`", decl.name.name))
            }
            false => {
                let input = lw.g.inputs.iter().any(|i| i.name == *name);
                input.then(|| format!("the name of `batch.{name}`"))
            }
        };
        if let Some(what) = taken {
            let msg = format!("`{name}` is {what}, give the state another name");
            return err(k.name.span, msg);
        }
        seen.push(&k.name);
        let Some(ty) = &k.ty else {
            match &k.init.kind {
                ExprKind::Name(n) if n == "model" => {}
                _ => {
                    return err(
                        k.init.span,
                        format!(
                            "a state is a copy of the model, as in `state {name} = model;`, or has a \
                             type, as in `state {name}: f32[K] = zeros;`"
                        ),
                    );
                }
            }
            let mut has = vec![k.params.is_empty(); names.len()];
            for pat in &k.params {
                for i in params_matching(&names, pat, &decl.name.name)? {
                    has[i] = true;
                }
            }
            let states = (0..names.len()).map(|i| {
                let (ty, _) = &lw.cx.models[m].params[i];
                let keeps = has[i] && !lw.frozen[i] && ty.dtype.is_float();
                let name = copied(name, &names[i].name);
                keeps.then(|| lw.g.add_state(&name, ty.clone(), Init::Zeros, None))
            });
            let copy = Copied {
                name: name.clone(),
                states: states.collect(),
            };
            if copy.states.iter().all(Option::is_none) {
                let msg = format!("`{name}` copies no param that trains");
                return err(k.name.span, msg);
            }
            lw.copies.push(copy);
            let v = Val::Model(m, Which::Copy(lw.copies.len() - 1));
            lw.bind(name, v, Binding::Train);
            continue;
        };
        let of = lw.eval_type(ty, &HashMap::new())?;
        if of.dtype != DType::F32 {
            let whole = match of.dtype {
                DType::I32 => format!(", write `{name} as i32` where a whole number is needed"),
                _ => String::new(),
            };
            let msg = format!("a state is f32, not {}{whole}", of.dtype.name());
            return err(ty.span, msg);
        }
        let start = init(lw, &k.init)?;
        let s = lw.g.add_state(name, of, start, None);
        let n = lw.leaf(Op::State(s), k.name.span);
        lw.write_type(n, ty);
        lw.bind(name, Val::Tensor(n), Binding::Train);
    }
    Ok(())
}

/// The graph that sets each copy to the params that a run starts from.
pub(crate) fn start(lw: &Lowerer, span: Span) -> R<Option<Graph>> {
    if lw.copies.is_empty() {
        return Ok(None);
    }
    let mut g = lw.g.declarations();
    g.inputs.clear();
    for c in &lw.copies {
        for (i, s) in c.states.iter().enumerate() {
            if let Some(s) = *s {
                let p = g
                    .push(Op::Param(i as u32), &[], None, origin(span))
                    .unwrap();
                g.add_update(Persistent::State(s), p);
            }
        }
    }
    valid(g, span).map(Some)
}

fn origin(span: Span) -> frugl_ir::Origin {
    frugl_ir::Origin {
        scope: "start".into(),
        phase: frugl_ir::Phase::Update,
        span: Some(frugl_ir::Span {
            file: 0,
            lo: span.lo,
            hi: span.hi,
        }),
        ..frugl_ir::Origin::default()
    }
}

/// Lowers the `update` clauses of `clauses` into the graph that runs after
/// the params are updated, or `None` without one. What an update computes from
/// the batch or from the params before their update stays in the graph of `lw`.
/// It goes to the other graph in a state, or right to the state that is
/// updated.
///
/// With `sums`, a step reads several batches, and an update that reads one of
/// them is an error.
pub(crate) fn after(
    lw: &mut Lowerer,
    clauses: &[&Clause],
    m: usize,
    step: &str,
    sums: bool,
) -> R<Option<Graph>> {
    let first = lw.g.nodes.len();
    let mut updates: Vec<(u32, NodeId, Span)> = Vec::new();
    lw.bind("model", Val::Model(m, Which::After), Binding::Train);
    for c in clauses {
        let ClauseKind::Update { name, value } = &c.kind else {
            continue;
        };
        match lw.local(&name.name).cloned() {
            Some(Val::Model(_, Which::Copy(k))) => {
                let params = lw.copies[k].states.clone();
                for (i, s) in params.into_iter().enumerate() {
                    let Some(s) = s else { continue };
                    // `teacher` and `model` are one param at a time.
                    for k in 0..lw.copies.len() {
                        if lw.copies[k].states[i].is_some() {
                            let n = lw.param(m, i, Which::Copy(k), name.span)?;
                            let name = lw.copies[k].name.clone();
                            lw.bind(&name, Val::Tensor(n), Binding::Train);
                        }
                    }
                    let n = lw.param(m, i, Which::After, name.span)?;
                    lw.bind("model", Val::Tensor(n), Binding::Train);
                    let ty = lw.g.states[s as usize].ty.clone();
                    let param = &lw.cx.models[m].decl.params[i].name.name;
                    let what = format!("`{}` at param `{param}`", name.name);
                    let v = lower_value(lw, value, &ty, &what)?;
                    for k in 0..lw.copies.len() {
                        if lw.copies[k].states[i].is_some() {
                            let name = lw.copies[k].name.clone();
                            lw.unbind(&name);
                        }
                    }
                    lw.unbind("model");
                    updates.push((s, v, c.span));
                }
            }
            Some(Val::Tensor(n)) if matches!(lw.g.node(n).op, Op::State(_)) => {
                let Op::State(s) = lw.g.node(n).op else {
                    unreachable!("matched above")
                };
                let ty = lw.g.states[s as usize].ty.clone();
                let what = format!("`{}`", name.name);
                let v = lower_value(lw, value, &ty, &what)?;
                updates.push((s, v, c.span));
            }
            _ => {
                let such = format!("state {} = model;", name.name);
                let hint = match name.name.as_str() {
                    "model" => "the optimizer updates the params of the model".into(),
                    _ => format!("declare it with a `state` line, such as `{such}`"),
                };
                return err(name.span, format!("`{}` is no state, {hint}", name.name));
            }
        }
        let twice = (updates.iter().enumerate())
            .find(|(i, u)| updates[..*i].iter().any(|v| v.0 == u.0))
            .map(|(_, u)| u.0);
        if let Some(s) = twice {
            let first = updates.iter().find(|u| u.0 == s).unwrap().2;
            let msg = format!("`{}` has two updates in one step", name.name);
            return Err(Diagnostic::new(name.span, msg).with_note(Some(first), "the first one"));
        }
    }
    lw.unbind("model");
    if updates.is_empty() {
        return Ok(None);
    }
    Cut::new(lw, first, step, sums).run(updates).map(Some)
}

/// The value `e` of an update of a state of type `ty`.
fn lower_value(lw: &mut Lowerer, e: &Expr, ty: &TensorType, what: &str) -> R<NodeId> {
    let v = lw.expr(e)?;
    let v = match v {
        Val::Num(n) => lw.constant(n, ty.clone(), e.span)?,
        Val::Tensor(n) => n,
        v => {
            let msg = format!("the update of {what} is {}", lw.describe(&v));
            return err(e.span, msg);
        }
    };
    let got = lw.ty(v);
    if got != ty {
        return err(e.span, format!("{what} is {ty}, its update is {got}"));
    }
    Ok(v)
}

/// Splits the nodes of the updates between the two graphs of a step.
struct Cut<'l, 'a> {
    lw: &'l mut Lowerer<'a>,
    /// The nodes from here on belong to the updates.
    first: usize,
    /// The name of the step, which the states between the graphs have.
    step: &'l str,
    sums: bool,
    /// Whether each node reads the batch or a param before its update, and
    /// whether it reads a param after it.
    before: Vec<bool>,
    after: Vec<bool>,
    /// The graph that runs after the update of the params.
    out: Graph,
    /// The nodes of it, by the node of the other graph.
    map: HashMap<NodeId, NodeId>,
}

impl<'l, 'a> Cut<'l, 'a> {
    fn new(lw: &'l mut Lowerer<'a>, first: usize, step: &'l str, sums: bool) -> Self {
        let g = &lw.g;
        let late: Vec<NodeId> = lw.after_nodes.values().copied().collect();
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for (i, n) in g.nodes.iter().enumerate() {
            let is_late = late.contains(&NodeId(i as u32));
            // With `accumulate` each batch draws the random numbers of a `let`.
            let drawn = sums && i < first && matches!(n.op, Op::Random { .. });
            let reads = matches!(n.op, Op::Input(_) | Op::Param(_)) && !is_late || drawn;
            before.push(reads || n.args.iter().any(|a| before[a.index()]));
            after.push(is_late || n.args.iter().any(|a| after[a.index()]));
        }
        Cut {
            out: Graph::default(),
            map: HashMap::new(),
            lw,
            first,
            step,
            sums,
            before,
            after,
        }
    }

    fn run(mut self, updates: Vec<(u32, NodeId, Span)>) -> R<Graph> {
        // The states that an update reads for another one. They have to keep
        // their values until then.
        let mut read = vec![false; self.lw.g.states.len()];
        for &(_, v, _) in &updates {
            self.reads(v, &mut read);
        }
        let mut late = Vec::new();
        for &(s, v, span) in &updates {
            let (reads, i) = (self.before[v.index()], v.index());
            if reads && self.sums {
                return err(
                    span,
                    "with `accumulate` a step reads several batches, so an update cannot read \
                     the batch, the params before the step or a `let` with random numbers",
                );
            }
            match reads && !self.after[i] && !read[s as usize] {
                true => self.lw.g.add_update(Persistent::State(s), v),
                false => late.push((s, v)),
            }
        }
        let mut done = Vec::new();
        for (s, v) in late {
            done.push((s, self.copy(v)));
        }
        let Cut {
            lw, first, mut out, ..
        } = self;
        prune(&mut lw.g, first);
        let nodes = std::mem::take(&mut out.nodes);
        let mut out = lw.g.declarations();
        out.inputs.clear();
        out.nodes = nodes;
        for (s, v) in done {
            out.add_update(Persistent::State(s), v);
        }
        Ok(out)
    }

    /// Marks the states that the graph after the update reads for `v`.
    fn reads(&self, v: NodeId, read: &mut [bool]) {
        let (mut todo, mut seen) = (vec![v], vec![false; v.index() + 1]);
        while let Some(x) = todo.pop() {
            let i = x.index();
            if std::mem::replace(&mut seen[i], true) || self.before[i] && !self.after[i] {
                continue;
            }
            let n = self.lw.g.node(x);
            if let Op::State(s) = n.op {
                read[s as usize] = true;
            }
            todo.extend(&n.args);
        }
    }

    /// The node `n` in the graph after the update.
    fn copy(&mut self, n: NodeId) -> NodeId {
        if let Some(&n) = self.map.get(&n) {
            return n;
        }
        let node = self.lw.g.node(n).clone();
        let i = n.index();
        // Carrying a value takes its bytes, so a repeated one is carried once.
        let repeats = matches!(node.op, Op::Broadcast | Op::Reshape | Op::Cast);
        let new = match self.before[i] && !self.after[i] && !repeats {
            true => {
                let k = self.lw.g.states.len();
                let name = format!("{}{KEEP}{k}", self.step);
                let s = (self.lw.g).add_state(&name, node.ty.clone(), Init::Zeros, None);
                self.lw.g.add_update(Persistent::State(s), n);
                Node {
                    op: Op::State(s),
                    args: Vec::new(),
                    ..node
                }
            }
            false => Node {
                args: node.args.iter().map(|&a| self.copy(a)).collect(),
                ..node
            },
        };
        self.out.nodes.push(new);
        let id = NodeId(self.out.nodes.len() as u32 - 1);
        self.map.insert(n, id);
        id
    }
}

/// Takes the nodes of `g` from `first` on away that nothing reads.
fn prune(g: &mut Graph, first: usize) {
    let mut live: Vec<bool> = (0..g.nodes.len()).map(|i| i < first).collect();
    for u in &g.updates {
        live[u.value.index()] = true;
    }
    for i in (first..g.nodes.len()).rev() {
        if live[i] {
            let args = g.nodes[i].args.clone();
            args.iter().for_each(|a| live[a.index()] = true);
        }
    }
    let mut map = vec![NodeId(0); g.nodes.len()];
    let mut nodes = Vec::new();
    for (i, mut n) in std::mem::take(&mut g.nodes).into_iter().enumerate() {
        if live[i] {
            n.args.iter_mut().for_each(|a| *a = map[a.index()]);
            map[i] = NodeId(nodes.len() as u32);
            nodes.push(n);
        }
    }
    g.nodes = nodes;
    (g.updates.iter_mut()).for_each(|u| u.value = map[u.value.index()]);
}
