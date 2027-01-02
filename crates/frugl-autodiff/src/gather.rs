//! What a program's optimizer step reads as the gradient: the gradient of
//! one batch or of several batches together, clipped by its global norm.

use crate::emit::Emit;
use crate::optim::{scalar, splat, state, update_origin};
use crate::{AdError, Step, error};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Node, NodeId, Op, Output, Persistent, ReduceOp, StateInfo,
    TensorType, UnaryOp, Update,
};
use std::collections::HashSet;

/// How the gradients of a `train` block reach its optimizer step.
#[derive(Clone, PartialEq, Debug)]
pub struct StepOptions {
    /// The params, by name, that keep their values: they get no gradient,
    /// no update and no optimizer state. Gradients still flow through
    /// them to the params that train. A param that param split makes from
    /// a slice of `P` is frozen with `P`.
    pub frozen: Vec<String>,
    /// The params, by name, that this step leaves to another one. As `frozen`,
    /// but they are stored like the params that train.
    pub kept: Vec<String>,
    /// Scale the gradients down so that their global norm, the square root
    /// of the sum of squares over every param, is at most this, as
    /// PyTorch's `clip_grad_norm_` does: by `max / (norm + 1e-6)` when
    /// that is below 1.
    pub clip_grad_norm: Option<f64>,
    /// Groups of params, by name, that are clipped by the norm of their own
    /// gradients, each with the largest one. `clip_grad_norm` is for the others.
    pub clips: Vec<(f64, Vec<String>)>,
    /// The name of an output for the global norm of all gradients as they were
    /// before the clip.
    pub grad_norm: Option<String>,
    /// The number of batches that one optimizer step reads. With more than
    /// one, the step graph is run once for each batch.
    pub accumulate: u64,
    /// The params that train are stored in bf16, each with a state `P.rest`
    /// in f16 for what that rounds off. The optimizer reads the sum of
    /// both and the forward pass the param alone.
    pub rest: bool,
}

impl Default for StepOptions {
    fn default() -> StepOptions {
        StepOptions {
            frozen: Vec::new(),
            kept: Vec::new(),
            clip_grad_norm: None,
            clips: Vec::new(),
            grad_norm: None,
            accumulate: 1,
            rest: false,
        }
    }
}

/// The runtime scalar that holds the 1-based number of the batch within an
/// optimizer step that accumulates gradients. No name in a program has a
/// dot.
pub const MICRO: &str = "accumulate.batch";

/// The prefix of the states that hold sums over the batches of an optimizer
/// step: the gradients of each param, as in `accumulate.grad.wte` (see
/// [`frugl_ir::grad_sum`]),
/// [`LOSS_SUM`] and [`DIVISOR`]. They are scratch memory: the first
/// batch of every step starts them again, so they are not part of a
/// checkpoint.
pub const ACCUM: &str = "accumulate.";

/// The state that sums the losses of a step whose loss divides by a number
/// of its batch, the sum of a mask, each times that number.
/// The output of a step that has it is the loss of the batches so far
/// together, so that of the last batch is the loss of the optimizer step.
/// Without it each output is the loss of one batch.
pub const LOSS_SUM: &str = "accumulate.loss";

/// The state that sums what the losses of the batches divide by, if that is a
/// number of the batch.
const DIVISOR: &str = "accumulate.divisor";

/// The most elements added into one f32 sum. A longer sum is split in two
/// levels, so that small squares are not rounded away against a large
/// running total.
const RUN: usize = 4096;

/// The gradients the optimizer step reads, in the order of `step.grads`,
/// and with accumulation the bool scalar that is true on the last batch,
/// the one that updates the params and the optimizer state.
///
/// With `accumulate` above 1, each param gets an f32 state
/// `accumulate.grad.<param>` that sums the gradients of the batches. The
/// first batch starts it again. The optimizer reads the sum divided by the
/// number of batches, which is the gradient of the mean loss over all of
/// them.
///
/// If the output `loss` divides by how many targets of its batch count (see
/// [`divisor`]), each gradient is first multiplied by that number and the sum
/// is divided by the sum of these numbers. A constant that the divisor adds
/// to the count is added to that sum once. For a loss
/// `X / D` that is the gradient of the sum of every `X` over the sum of
/// every `D`, the loss of one large batch. The output becomes that loss too
/// (see [`LOSS_SUM`]).
///
/// Clipping applies to what the optimizer reads, so with both, the norm is
/// that of the gradient of all batches.
pub(crate) fn gather(
    step: &mut Step,
    loss: &str,
    o: &StepOptions,
) -> Result<(Vec<NodeId>, Option<NodeId>), AdError> {
    let mut e = Emit {
        g: &mut step.graph,
        origin: update_origin("update"),
    };
    let f32s = TensorType::scalar(DType::F32);
    let mut ds: Vec<NodeId> = step.grads.iter().map(|x| x.1).collect();
    let mut last = None;
    if o.accumulate > 1 {
        let micro = scalar(&mut e, MICRO)?;
        let one = e.konst(1.0, &f32s);
        let n = e.konst(o.accumulate as f64, &f32s);
        let later = e.bin(BinaryOp::Gt, micro, one);
        last = Some(e.bin(BinaryOp::Ge, micro, n));
        // Adds `x` to its sum over the batches so far, the state `name`.
        let sum = |e: &mut Emit, name: &str, x: NodeId| -> Result<NodeId, AdError> {
            let ty = e.ty(x);
            let acc = state(e.g, name, &ty, Init::Zeros, None)?;
            let old = e.op(Op::State(acc), &[]);
            let zero = e.konst(0.0, &ty);
            let later = e.broadcast(later, &ty.with_dtype(DType::Bool));
            let kept = e.select(later, old, zero);
            let sum = e.add(kept, x);
            e.g.add_update(Persistent::State(acc), sum);
            Ok(sum)
        };
        // What the gradients of this batch are multiplied by and what their
        // sum is divided by.
        let out = e.g.outputs.iter().position(|x| x.name == loss);
        let out = out.expect("the loss has a gradient");
        let mut weights = None;
        if let Some(t) = divisor(e.g, e.g.outputs[out].node)? {
            let value = e.g.outputs[out].node;
            let ty = e.ty(value);
            let d = e.reshape(t.count, &TensorType::scalar(e.ty(t.count).dtype));
            let mut d = cast(&mut e, d, &f32s);
            let mut total = sum(&mut e, &format!("{ACCUM}divisor"), d)?;
            if t.least > 0.0 {
                let least = e.konst(t.least, &f32s);
                total = e.bin(BinaryOp::Max, total, least);
            }
            if t.plus > 0.0 {
                // The divisor of a batch adds the constant too, but a batch
                // without a target still adds nothing.
                let plus = e.konst(t.plus, &f32s);
                total = e.add(total, plus);
                let none = e.konst(0.0, &f32s);
                let any = e.bin(BinaryOp::Gt, d, none);
                let plus = e.select(any, plus, none);
                d = e.add(d, plus);
            }
            let x = e.reshape(value, &TensorType::scalar(ty.dtype));
            let x = cast(&mut e, x, &f32s);
            let x = e.mul(x, d);
            let losses = sum(&mut e, LOSS_SUM, x)?;
            let mean = e.div(losses, total);
            let mean = cast(&mut e, mean, &TensorType::scalar(ty.dtype));
            e.g.outputs[out].node = e.reshape(mean, &ty);
            weights = Some((d, total));
        }
        for (d, &(p, _)) in ds.iter_mut().zip(&step.grads) {
            let (name, ty) = {
                let info = &e.g.params[p as usize];
                (info.name.clone(), info.ty.clone())
            };
            let wide = ty.with_dtype(DType::F32);
            e.origin = update_origin(&format!("update/{name}"));
            let mut g = cast(&mut e, *d, &wide);
            if let Some((w, _)) = weights {
                let w = e.broadcast(w, &wide);
                g = e.mul(g, w);
            }
            let sum = sum(&mut e, &frugl_ir::grad_sum(&name), g)?;
            let n = match weights {
                Some((_, total)) => e.broadcast(total, &wide),
                None => e.konst(o.accumulate as f64, &wide),
            };
            let mean = e.div(sum, n);
            *d = cast(&mut e, mean, &ty);
        }
    }
    let roots: Vec<u32> = (step.grads.iter())
        .map(|&(p, _)| crate::optim::root(e.g, p))
        .collect();
    // The gradients of each group, those that no `clips` names last.
    let mut groups: Vec<(Option<f64>, Vec<usize>)> =
        o.clips.iter().map(|c| (Some(c.0), Vec::new())).collect();
    groups.push((o.clip_grad_norm, Vec::new()));
    for (i, &p) in roots.iter().enumerate() {
        let name = &e.g.params[p as usize].name;
        let k = o.clips.iter().position(|c| c.1.contains(name));
        groups[k.unwrap_or(o.clips.len())].1.push(i);
    }
    let mut all = None;
    for (max, members) in groups {
        if members.is_empty() || max.is_none() && o.grad_norm.is_none() {
            continue;
        }
        e.origin = update_origin("update");
        let squares: Vec<NodeId> = members
            .iter()
            .map(|&i| sum_squares(&mut e, ds[i]))
            .collect();
        let total = squares
            .into_iter()
            .reduce(|a, b| e.add(a, b))
            .expect("there is a gradient");
        if o.grad_norm.is_some() {
            all = Some(match all {
                Some(all) => e.add(all, total),
                None => total,
            });
        }
        let Some(max) = max else { continue };
        let norm = e.un(UnaryOp::Sqrt, total);
        let eps = e.konst(1e-6, &f32s);
        let den = e.add(norm, eps);
        let max = e.konst(max, &f32s);
        let coef = e.div(max, den);
        let one = e.konst(1.0, &f32s);
        let scale = e.bin(BinaryOp::Min, coef, one);
        for i in members {
            let ty = e.ty(ds[i]);
            let name = e.g.params[step.grads[i].0 as usize].name.clone();
            e.origin = update_origin(&format!("update/{name}"));
            let s = splat(&mut e, scale, &ty);
            ds[i] = e.mul(ds[i], s);
        }
    }
    if let (Some(name), Some(all)) = (&o.grad_norm, all) {
        e.origin = update_origin("update");
        let norm = e.un(UnaryOp::Sqrt, all);
        e.g.add_output(name, norm);
    }
    Ok((ds, last))
}

/// Whether state `s` holds a sum over the batches of an optimizer step (see
/// [`ACCUM`]). An optimizer's own state may be called `accumulate` too, and
/// belongs to a param.
pub fn is_sum(s: &StateInfo) -> bool {
    s.param.is_none() && s.name.starts_with(ACCUM)
}

/// The part of `step`, a step that accumulates gradients, that runs after
/// the sums of its last batch: what the optimizer reads, the update of each
/// param and its optimizer state and, if the step sums the losses, the loss.
/// It reads each sum where the step adds to it, from its state as given, and
/// reads no batch. So a caller that adds up the sums of every batch in the
/// order of the step, writes them to the states and runs this with
/// [`MICRO`] at the number of batches gets the bits of the step's last
/// batch. Other outputs are left out.
///
/// The graph has the params, states and runtime scalars of `step` and no
/// inputs. It updates no sum.
pub fn update_of_sums(step: &Graph) -> Result<Graph, String> {
    let mut sum_of = vec![None; step.nodes.len()];
    for u in &step.updates {
        if let Persistent::State(s) = u.target
            && is_sum(&step.states[s as usize])
        {
            sum_of[u.value.index()] = Some(s);
        }
    }
    let nodes: Vec<Node> = (step.nodes.iter().zip(&sum_of))
        .map(|(n, s)| match *s {
            Some(s) => Node {
                op: Op::State(s),
                args: Vec::new(),
                ty: n.ty.clone(),
                origin: n.origin.clone(),
            },
            None => n.clone(),
        })
        .collect();
    let mut batch = Vec::with_capacity(nodes.len());
    for n in &nodes {
        let reads = matches!(n.op, Op::Input(_)) || n.args.iter().any(|a| batch[a.index()]);
        batch.push(reads);
    }
    let updates: Vec<&Update> = (step.updates.iter())
        .filter(|u| !matches!(u.target, Persistent::State(s) if is_sum(&step.states[s as usize])))
        .collect();
    if updates.iter().any(|u| batch[u.value.index()]) {
        return Err("internal error: an update reads the batch and not only the sums".into());
    }
    let outputs: Vec<&Output> = (step.outputs.iter())
        .filter(|o| !batch[o.node.index()])
        .collect();
    kept(step, nodes, false, &updates, &outputs)
}

/// The part of `step`, a step that accumulates gradients, that runs for
/// each batch before [`update_of_sums`]: the sums and the outputs, without
/// the update of any param or optimizer state. Run with [`MICRO`] at 1 it
/// starts each sum again. It makes the same sums as `step` does, with the
/// same bits, and on a GPU it reads and writes each sum no more after
/// that sum is final.
pub fn sums_of_batch(step: &Graph) -> Result<Graph, String> {
    let updates: Vec<&Update> = (step.updates.iter())
        .filter(|u| matches!(u.target, Persistent::State(s) if is_sum(&step.states[s as usize])))
        .collect();
    let outputs: Vec<&Output> = step.outputs.iter().collect();
    kept(step, step.nodes.clone(), true, &updates, &outputs)
}

/// What is left of `step`, a step that accumulates gradients, for a batch
/// whose loss and gradients are 0 and that is not the last one of its
/// optimizer step: the batch adds its targets to the sum that the loss
/// divides by and 0 to every other sum, so none of these computes the model.
/// The first batch starts the sums again. The loss is given as 0.
///
/// The graph has the params, states, runtime scalars and inputs of `step`.
/// `None` if a sum has another form than [`gather`] gives it.
pub fn count_of_batch(step: &Graph) -> Result<Option<Graph>, String> {
    // Whether each node reads only states and runtime scalars.
    let mut own: Vec<bool> = Vec::with_capacity(step.nodes.len());
    for n in &step.nodes {
        let alone = !matches!(n.op, Op::Input(_) | Op::Param(_));
        own.push(alone && n.args.iter().all(|a| own[a.index()]));
    }
    let mut updates = Vec::new();
    for u in &step.updates {
        let Persistent::State(s) = u.target else {
            continue;
        };
        let s = &step.states[s as usize];
        if !is_sum(s) {
            continue;
        }
        let mut u = u.clone();
        if s.name != DIVISOR {
            let sum = step.node(u.value);
            let before = sum.args.iter().find(|a| own[a.index()]);
            match (&sum.op, before) {
                (Op::Binary(BinaryOp::Add), Some(&old)) => u.value = old,
                _ => return Ok(None),
            }
        }
        updates.push(u);
    }
    let mut nodes = step.nodes.clone();
    let mut outputs = step.outputs.clone();
    for o in &mut outputs {
        nodes.push(Node {
            op: Op::Const(0.0),
            args: Vec::new(),
            ..step.node(o.node).clone()
        });
        o.node = NodeId(nodes.len() as u32 - 1);
    }
    let updates: Vec<&Update> = updates.iter().collect();
    let outputs: Vec<&Output> = outputs.iter().collect();
    kept(step, nodes, true, &updates, &outputs).map(Some)
}

/// The graph of the params, states and scalars of `step`, and with
/// `inputs` its inputs, with `nodes`, its nodes or ones in their place,
/// that makes `updates` and `outputs` and keeps only the nodes they need.
fn kept(
    step: &Graph,
    nodes: Vec<Node>,
    inputs: bool,
    updates: &[&Update],
    outputs: &[&Output],
) -> Result<Graph, String> {
    let mut live = vec![false; nodes.len()];
    let mut todo: Vec<NodeId> = (updates.iter().map(|u| u.value))
        .chain(outputs.iter().map(|o| o.node))
        .collect();
    while let Some(x) = todo.pop() {
        if !std::mem::replace(&mut live[x.index()], true) {
            todo.extend(&nodes[x.index()].args);
        }
    }
    let mut out = Graph {
        params: step.params.clone(),
        states: step.states.clone(),
        scalars: step.scalars.clone(),
        inputs: if inputs {
            step.inputs.clone()
        } else {
            Vec::new()
        },
        ..Graph::default()
    };
    let mut new = vec![NodeId(0); nodes.len()];
    for (i, mut n) in nodes.into_iter().enumerate().filter(|(i, _)| live[*i]) {
        for a in &mut n.args {
            *a = new[a.index()];
        }
        out.nodes.push(n);
        new[i] = NodeId(out.nodes.len() as u32 - 1);
    }
    for o in outputs {
        out.add_output(&o.name, new[o.node.index()]);
    }
    for u in updates {
        out.add_update(u.target, new[u.value.index()]);
    }
    if let Err(e) = out.validate() {
        let e: Vec<String> = e.iter().map(|e| e.to_string()).collect();
        return Err(format!("internal error: {}", e.join(", ")));
    }
    Ok(out)
}

/// The number of targets of the batch, a node of `g`, that its output `loss`
/// divides by, and what it adds to it, as in `sum(batch.mask) + 1e-8`. `None`
/// for any other loss.
pub fn targets_of_loss(g: &Graph, loss: &str) -> Option<(NodeId, f64)> {
    let loss = g.output(loss)?;
    divisor(g, loss).ok().flatten().map(|t| (t.count, t.plus))
}

/// Whether the output `loss` of `g` is a sum of the cross entropy of each
/// target, times numbers of that target, over a constant or over the number of
/// targets as in [`targets_of_loss`]. The step of several batches is then the
/// same in whatever batch a row is, as long as the logits of a row read no
/// other row. A loss with any other number of the batch, such as
/// `max(batch.adv)`, or with more terms is not.
pub fn sums_targets(g: &Graph, loss: &str) -> bool {
    let Some(mut x) = g.output(loss) else {
        return false;
    };
    let mut counted = false;
    loop {
        let node = g.node(x);
        x = match (&node.op, &node.args[..]) {
            (Op::SoftmaxXent { .. }, _) => return true,
            (Op::Binary(BinaryOp::Div), &[a, d]) if of_target(g, d) => a,
            (Op::Binary(BinaryOp::Div), &[a, d])
                if !counted && is_whole(g, d) && targets(g, d).is_some() =>
            {
                counted = true;
                a
            }
            (Op::Binary(BinaryOp::Mul), &[a, b]) if of_target(g, b) => a,
            (Op::Binary(BinaryOp::Mul), &[a, b]) if of_target(g, a) => b,
            (
                Op::Unary(UnaryOp::Neg)
                | Op::Reshape
                | Op::Cast
                | Op::Reduce {
                    op: ReduceOp::Sum, ..
                },
                &[a],
            ) => a,
            // Also a sum that is broadcast, which meets numbers of other rows.
            _ => return false,
        };
    }
}

/// Whether `parts` takes `x` and all that it is computed from: it gives the
/// arguments of a node that count, or `None` for a node that must not be there.
fn made_of(g: &Graph, x: NodeId, parts: impl Fn(&Node) -> Option<&[NodeId]>) -> bool {
    let mut todo = vec![x];
    let mut seen = vec![false; g.nodes.len()];
    while let Some(x) = todo.pop() {
        if std::mem::replace(&mut seen[x.index()], true) {
            continue;
        }
        match parts(g.node(x)) {
            Some(args) => todo.extend(args),
            None => return false,
        }
    }
    true
}

/// Whether each element of `x` is made of constants and of the inputs of one
/// target.
fn of_target(g: &Graph, x: NodeId) -> bool {
    made_of(g, x, |node| match node.op {
        Op::Input(_) | Op::Const(_) => Some(&[]),
        Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Reshape | Op::Cast | Op::Broadcast => {
            Some(&node.args)
        }
        _ => None,
    })
}

/// The number of targets that weighs a batch.
#[derive(Clone, Copy)]
struct Targets {
    /// The sum of a mask.
    count: NodeId,
    /// The divisor is at least this, as in `max(count, 1.0)`, or 0.
    least: f64,
    /// What the divisor adds to the count, as in `count + 1e-8`.
    plus: f64,
    /// What the divisor divides the count by, as `mean` does.
    over: f64,
}

/// The targets that weigh the batch: those of `D` in a loss `X / D` where `D`
/// is the sum of a mask, as `sum(batch.mask)` is, or stands for it (see
/// [`targets`]). The division may also be inside a sum, be a product with
/// `1 / D` or be in the terms of a sum. `None` if the loss does not divide by
/// a number of the batch in these ways or if two terms divide by the sums of
/// different masks. A divisor of each row is not a number of the batch.
///
/// Any other number that depends on the batch but on no param or state is an
/// error as a divisor: it can be 0 or negative, so it is no weight for a batch.
fn divisor(g: &Graph, loss: NodeId) -> Result<Option<Targets>, AdError> {
    // Whether each node depends on an input and whether on a param or state.
    let mut reads: Vec<(bool, bool)> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let own = (
            matches!(n.op, Op::Input(_)),
            matches!(n.op, Op::Param(_) | Op::State(_)),
        );
        let all = n.args.iter().map(|a| reads[a.index()]);
        reads.push(all.fold(own, |x, y| (x.0 || y.0, x.1 || y.1)));
    }
    let batch = |x: NodeId| reads[x.index()] == (true, false);
    let trained = |x: NodeId| reads[x.index()].1;
    // Columns are named `batch.x` and the batches of all other data are not.
    let columns = g.inputs.iter().any(|i| i.name.starts_with("batch."));
    let mut found: Vec<Targets> = Vec::new();
    // The nodes that the loss is linear in, and the numbers of the batch that
    // these are multiplied by, which have `true`.
    let mut todo = vec![(loss, false)];
    let mut seen = vec![[false; 2]; g.nodes.len()];
    while let Some((x, factor)) = todo.pop() {
        if std::mem::replace(&mut seen[x.index()][usize::from(factor)], true) {
            continue;
        }
        let node = g.node(x);
        match (&node.op, &node.args[..]) {
            (Op::Binary(BinaryOp::Div), &[a, d]) if batch(d) && is_whole(g, d) => {
                match targets(g, d) {
                    // The mean of numbers of the batch is no `1 / D`.
                    _ if factor && batch(a) && is_whole(g, a) => {}
                    Some(t) => found.push(t),
                    // Such as numbers of the batch scaled by their largest.
                    None if factor && !columns => todo.push((a, true)),
                    None if columns => {
                        return Err(error(
                            None,
                            "with `accumulate`, the loss cannot divide by a number of the batch \
                             such as `sum(batch.weight)`, which differs from batch to batch. \
                             Divide by a constant, as in `mean(X * batch.weight)`, or by a count, \
                             as in `max(sum((batch.weight != 0.0) as f32), 1.0)`",
                        ));
                    }
                    None => {
                        return Err(error(
                            None,
                            "with `accumulate`, the only number of the batch that the loss can \
                             divide by is how many targets a mask counts. Divide by \
                             `sum(batch.mask)`, `max(sum(batch.mask), 1.0)`, \
                             `sum(batch.mask) + 1e-8`, `mean(batch.mask)` or a constant such as \
                             `(B * T)`",
                        ));
                    }
                }
            }
            (Op::Binary(BinaryOp::Div), &[a, d]) if !trained(d) => todo.push((a, factor)),
            (Op::Binary(BinaryOp::Mul), &[a, b]) if factor => todo.extend([(a, true), (b, true)]),
            (Op::Binary(BinaryOp::Mul), &[a, b]) if !trained(b) => {
                todo.extend([(a, false), (b, true)]);
            }
            (Op::Binary(BinaryOp::Mul), &[a, b]) if !trained(a) => {
                todo.extend([(b, false), (a, true)]);
            }
            (Op::Binary(BinaryOp::Add | BinaryOp::Sub), &[a, b]) if !factor => {
                todo.extend([(a, false), (b, false)]);
            }
            (Op::Where, &[c, a, b]) if !factor && !trained(c) => {
                todo.extend([(a, false), (b, false)]);
            }
            (
                Op::Reduce {
                    op: ReduceOp::Sum, ..
                },
                &[a],
            ) if !factor => todo.push((a, false)),
            (
                Op::Unary(UnaryOp::Neg)
                | Op::Reshape
                | Op::Cast
                | Op::Broadcast
                | Op::Permute(_)
                | Op::Slice { .. },
                &[a],
            ) => todo.push((a, factor)),
            _ => {}
        }
    }
    let Some(&first) = found.first() else {
        return Ok(None);
    };
    if !found.iter().all(|t| same(g, first.count, t.count)) {
        return Ok(None);
    }
    if found.iter().any(|t| t.plus != first.plus) {
        return Err(error(
            None,
            "with `accumulate`, the terms of the loss that divide by the same count of targets \
             must add the same constant to it",
        ));
    }
    let least = found.iter().fold(0.0, |x: f64, t| x.max(t.least));
    Ok(Some(Targets { least, ..first }))
}

/// Whether `x` is one number for the whole batch, also where it is broadcast.
/// The sum of each row is not, even if the batch has one row.
fn is_whole(g: &Graph, x: NodeId) -> bool {
    let node = g.node(x);
    match node.op {
        Op::Reshape | Op::Broadcast | Op::Cast => is_whole(g, node.args[0]),
        _ => g.ty(x).shape.is_empty(),
    }
}

/// The targets that the divisor `d` stands for: the sum of a mask, `mean(m)`,
/// which is the sum divided by a constant, or `max(d, c)` or `d + c` of these.
/// The constant is at most one target. A batch with a target is divided by the
/// same as without the `max`. One without a target has the weight 0, so that
/// it adds nothing to the step.
fn targets(g: &Graph, d: NodeId) -> Option<Targets> {
    let node = g.node(d);
    let number = |x: NodeId| match g.node(x).op {
        Op::Const(c) => Some(c),
        _ => None,
    };
    match (&node.op, &node.args[..]) {
        (Op::Binary(op @ (BinaryOp::Max | BinaryOp::Add)), &[a, b]) => {
            let (x, c) = match number(a) {
                Some(c) => (b, c),
                None => (a, number(b)?),
            };
            let t = targets(g, x).filter(|t| t.least == 0.0 && t.plus == 0.0)?;
            // In targets.
            let c = c * t.over;
            match op {
                BinaryOp::Max => (c <= 1.0).then_some(Targets { least: c, ..t }),
                _ => ((0.0..=1.0).contains(&c)).then_some(Targets { plus: c, ..t }),
            }
        }
        (Op::Binary(BinaryOp::Div), &[a, b]) => {
            let (t, c) = (targets(g, a)?, number(b)?);
            (c > 0.0).then_some(Targets {
                over: t.over * c,
                ..t
            })
        }
        (Op::Reshape | Op::Broadcast | Op::Cast, &[a]) => targets(g, a),
        _ => counts(g, d).then_some(Targets {
            count: d,
            least: 0.0,
            plus: 0.0,
            over: 1.0,
        }),
    }
}

/// Whether `x` is the sum of a mask.
fn counts(g: &Graph, x: NodeId) -> bool {
    let node = g.node(x);
    match node.op {
        Op::Reduce {
            op: ReduceOp::Sum, ..
        } => is_mask(g, node.args[0]) || counts(g, node.args[0]),
        Op::Reshape | Op::Cast => counts(g, node.args[0]),
        _ => false,
    }
}

/// Whether every element of `x` is 0 or 1: `batch.mask`, a condition as a
/// number and what is picked from or the product of such values.
fn is_mask(g: &Graph, x: NodeId) -> bool {
    made_of(g, x, |node| match node.op {
        Op::Input(i) if g.inputs[i as usize].name == "mask" => Some(&[]),
        Op::Const(c) if c == 0.0 || c == 1.0 => Some(&[]),
        Op::Cast if g.ty(node.args[0]).dtype == DType::Bool => Some(&[]),
        Op::Where => Some(&node.args[1..]),
        Op::Cast
        | Op::Binary(BinaryOp::Mul)
        | Op::Reshape
        | Op::Broadcast
        | Op::Permute(_)
        | Op::Slice { .. } => Some(&node.args),
        _ => None,
    })
}

/// Whether two nodes are computed in the same way.
fn same(g: &Graph, a: NodeId, b: NodeId) -> bool {
    let mut todo = vec![(a, b)];
    let mut seen = HashSet::new();
    while let Some((a, b)) = todo.pop() {
        if a == b || !seen.insert((a, b)) {
            continue;
        }
        let (x, y) = (g.node(a), g.node(b));
        if x.op != y.op || x.ty != y.ty || x.args.len() != y.args.len() {
            return false;
        }
        todo.extend(x.args.iter().copied().zip(y.args.iter().copied()));
    }
    true
}

pub fn cast(e: &mut Emit, x: NodeId, ty: &TensorType) -> NodeId {
    if e.ty(x) == *ty {
        x
    } else {
        e.typed(Op::Cast, &[x], ty)
    }
}

/// The sum of the squares of `d` as an f32 scalar.
fn sum_squares(e: &mut Emit, d: NodeId) -> NodeId {
    let ty = e.ty(d);
    let n = ty.elems();
    let block = (2..=n.isqrt()).rev().find(|b| n.is_multiple_of(*b));
    let d = match block {
        Some(b) if n > RUN => e.reshape(d, &ty.with_shape([n / b, b])),
        _ => d,
    };
    let ty = e.ty(d).with_dtype(DType::F32);
    let x = cast(e, d, &ty);
    let mut s = e.mul(x, x);
    for axis in (0..ty.rank()).rev() {
        s = e.sum(s, vec![axis], false);
    }
    s
}
