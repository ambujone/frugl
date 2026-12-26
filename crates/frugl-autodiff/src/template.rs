//! Instantiation of a program's own optimizer step.

use crate::emit::Emit;
use crate::gather::{StepOptions, gather};
use crate::optim::{differentiate, root, scalar, state, update_origin};
use crate::{AdError, Step};
use frugl_ir::{DType, Graph, Init, NodeId, Op, Origin, Persistent, TensorType};

/// Builds one training step like [`build_step`](crate::build_step), with the
/// update given by `template`, an optimizer's step for a single parameter.
///
/// In the template every value is a scalar: `params[0]` is the parameter,
/// `inputs[0]` its gradient, every state belongs to `params[0]` and the
/// updates give the new values of the parameter and its states. For each
/// parameter `P` with gradient `G` the template is copied with `params[0]`
/// read as `P` and `inputs[0]` as `G`. Each state `s` becomes the state
/// `s.P` with `P`'s shape and the template's init. Runtime scalars are
/// shared with the step graph by name. Elementwise ops are applied at `P`'s
/// shape. Constants they read become constants of `P`'s shape. Values
/// that depend only on runtime scalars and constants, such as the bias
/// correction `1 - b1 ** t`, are computed once for all parameters and
/// broadcast where an update reads them.
pub fn build_template_step(fwd: &Graph, loss: &str, template: &Graph) -> Result<Step, AdError> {
    let t = Template::Each(template);
    build_template_step_with(fwd, loss, t, &[], &StepOptions::default())
}

/// An optimizer's step for one parameter.
#[derive(Clone, Copy, Debug)]
pub enum Template<'a> {
    /// A step in which every value is a scalar, applied elementwise at the
    /// shape of each parameter, as [`build_template_step`] says.
    Each(&'a Graph),
    /// A step built for parameters of one type each, such as the step of
    /// Muon, which multiplies matrices. A parameter takes the one whose
    /// `params[0]` has its type, with no change to its ops. `name` is the
    /// optimizer's, for errors.
    At { name: &'a str, steps: &'a [Graph] },
}

/// As [`build_template_step`], with groups of params that use other
/// templates, with the params that `o` freezes left without a gradient and
/// an update, and with the gradient that each update reads accumulated over
/// batches and clipped as `o` says.
///
/// Each group lists the params that use its template by their names in
/// `fwd`. A param that param split makes from a slice of `P`, such as
/// `P.0`, uses the template of `P`. A param in no group uses `template`.
///
/// A step that accumulates runs once for each batch, with the runtime
/// scalar [`MICRO`](crate::MICRO) counting the batches from 1. Every run
/// adds its gradients to their sums. Only the last one changes the params
/// and the optimizer state: on the others each update writes back the old
/// value.
///
/// A [`Template::At`] step of a group is used for the params of its type.
/// A param of a type it was not built for is an error.
pub fn build_template_step_with(
    fwd: &Graph,
    loss: &str,
    template: Template,
    groups: &[(&[String], Template)],
    o: &StepOptions,
) -> Result<Step, AdError> {
    let templates: Vec<Template> = std::iter::once(template)
        .chain(groups.iter().map(|g| g.1))
        .collect();
    // Every graph of every template, with the template it belongs to.
    let mut graphs: Vec<(usize, &Graph)> = Vec::new();
    for (k, t) in templates.iter().enumerate() {
        match *t {
            Template::Each(g) => {
                check(g, true)?;
                graphs.push((k, g));
            }
            Template::At { steps, .. } => {
                for g in steps {
                    check(g, false)?;
                    graphs.push((k, g));
                }
            }
        }
    }
    let uniforms: Vec<Vec<bool>> = graphs.iter().map(|(_, t)| uniform(t)).collect();
    let mut shared: Vec<Vec<Option<NodeId>>> = graphs
        .iter()
        .map(|(_, t)| vec![None; t.nodes.len()])
        .collect();
    let mut step = differentiate(fwd, loss, &o.frozen)?;
    let (ds, last) = gather(&mut step, loss, o)?;
    for (&(p, _), d) in step.grads.iter().zip(ds) {
        let g = &step.graph;
        let name = &g.params[root(g, p) as usize].name;
        let ty = &g.params[p as usize].ty;
        let k = groups
            .iter()
            .position(|(params, _)| params.contains(name))
            .map_or(0, |i| i + 1);
        let each = matches!(templates[k], Template::Each(_));
        let found = (graphs.iter()).position(|&(j, t)| j == k && (each || t.params[0].ty == *ty));
        let Some(i) = found else {
            let Template::At { name: opt, steps } = templates[k] else {
                unreachable!("an elementwise step takes every param")
            };
            let built: Vec<String> = steps.iter().map(|t| t.params[0].ty.to_string()).collect();
            let pname = &g.params[p as usize].name;
            return Err(AdError::new(
                None,
                format!(
                    "optimizer `{opt}` has no step for param `{pname}` of type {ty}, only for {}: leave `{name}` out of the params of `{opt}` to update it with another optimizer",
                    built.join(", ")
                ),
            ));
        };
        Instance {
            g: &mut step.graph,
            t: graphs[i].1,
            each,
            uniform: &uniforms[i],
            shared: &mut shared[i],
            last,
            rest: o.rest,
        }
        .param(p, d)?;
    }
    Ok(step)
}

/// Checks a template: elementwise with every value a scalar if `each`,
/// else with the param, its gradient and its states of one type.
fn check(t: &Graph, each: bool) -> Result<(), AdError> {
    let bad = |m: &str| Err(AdError::new(None, format!("invalid optimizer step: {m}")));
    if t.params.len() != 1 || t.inputs.len() != 1 {
        return bad("it needs one param and one gradient input");
    }
    if t.states.iter().any(|s| s.param != Some(0)) {
        return bad("every state must belong to the param");
    }
    let ty = &t.params[0].ty;
    if each && t.nodes.iter().any(|n| n.ty.rank() != 0) {
        return bad("every value must be a scalar");
    }
    if !each && (t.inputs[0].ty != *ty || t.states.iter().any(|s| s.ty != *ty)) {
        return bad("the gradient and the states need the type of the param");
    }
    if let Err(e) = t.validate() {
        let msgs: Vec<String> = e.iter().map(|e| e.to_string()).collect();
        return bad(&msgs.join(", "));
    }
    Ok(())
}

/// For each template node, whether it depends only on runtime scalars and
/// constants, so that its value is the same for every parameter.
fn uniform(t: &Graph) -> Vec<bool> {
    let mut u: Vec<bool> = Vec::with_capacity(t.nodes.len());
    for n in &t.nodes {
        let v = match n.op {
            Op::Param(_) | Op::Input(_) | Op::State(_) => false,
            _ => n.args.iter().all(|a| u[a.index()]),
        };
        u.push(v);
    }
    u
}

struct Instance<'a> {
    g: &'a mut Graph,
    t: &'a Graph,
    /// Whether `t` is elementwise, rather than built for the param's type.
    each: bool,
    uniform: &'a [bool],
    /// The step graph's node for each uniform template node, once built.
    shared: &'a mut [Option<NodeId>],
    /// The bool scalar that is true when the step applies its updates, for
    /// a step that accumulates gradients.
    last: Option<NodeId>,
    /// See [`StepOptions::rest`].
    rest: bool,
}

/// The type of a template value of type `t` in the update of a parameter of
/// type `p`: `p`'s shape and `p`'s dtype in place of f32.
fn at(p: &TensorType, t: &TensorType) -> TensorType {
    let dtype = if t.dtype == DType::F32 {
        p.dtype
    } else {
        t.dtype
    };
    TensorType::new(dtype, p.shape.clone())
}

impl Instance<'_> {
    fn origin(&self, i: usize, scope: &str) -> Origin {
        Origin {
            span: self.t.nodes[i].origin.span,
            ..update_origin(scope)
        }
    }

    fn push(
        &mut self,
        op: Op,
        args: &[NodeId],
        ty: Option<TensorType>,
        origin: Origin,
    ) -> Result<NodeId, AdError> {
        let name = op.name();
        self.g
            .push(op, args, ty, origin)
            .map_err(|m| AdError::new(None, format!("optimizer step: {name}: {m}")))
    }

    /// The value of uniform template node `i`, built once for all params.
    fn shared(&mut self, i: usize) -> Result<NodeId, AdError> {
        if let Some(n) = self.shared[i] {
            return Ok(n);
        }
        let t = self.t;
        let node = &t.nodes[i];
        let origin = self.origin(i, "update");
        let n = match node.op {
            Op::Scalar(s) => scalar(&mut Emit { g: self.g, origin }, &t.scalars[s as usize].name)?,
            _ => {
                let args = node
                    .args
                    .iter()
                    .map(|a| self.shared(a.index()))
                    .collect::<Result<Vec<_>, _>>()?;
                let declared = node.op.is_declared().then(|| node.ty.clone());
                self.push(node.op.clone(), &args, declared, origin)?
            }
        };
        self.shared[i] = Some(n);
        Ok(n)
    }

    /// Template node `i` at the type of param `ty`. Values not built yet are
    /// uniform: a constant becomes a constant of `ty`'s shape, anything else
    /// is built once and broadcast.
    fn value(
        &mut self,
        i: usize,
        vals: &mut [Option<NodeId>],
        ty: &TensorType,
        scope: &str,
    ) -> Result<NodeId, AdError> {
        if let Some(v) = vals[i] {
            return Ok(v);
        }
        let node = &self.t.nodes[i];
        let want = at(ty, &node.ty);
        let origin = self.origin(i, scope);
        let v = match node.op {
            Op::Const(c) => self.push(Op::Const(c), &[], Some(want), origin)?,
            _ => {
                let s = self.shared(i)?;
                let mut e = Emit { g: self.g, origin };
                let s = if e.ty(s).dtype == want.dtype {
                    s
                } else {
                    e.typed(Op::Cast, &[s], &TensorType::scalar(want.dtype))
                };
                e.broadcast(s, &want)
            }
        };
        vals[i] = Some(v);
        Ok(v)
    }

    /// Appends the update of param `p` with gradient `d`.
    fn param(&mut self, p: u32, d: NodeId) -> Result<(), AdError> {
        let t = self.t;
        let (name, ty) = {
            let info = &self.g.params[p as usize];
            (info.name.clone(), info.ty.clone())
        };
        let scope = format!("update/{name}");
        let states = t
            .states
            .iter()
            .map(|s| {
                let sname = format!("{}.{name}", s.name);
                state(self.g, &sname, &at(&ty, &s.ty), s.init.clone(), Some(p))
            })
            .collect::<Result<Vec<u32>, _>>()?;
        // The rest is at most a 256th of the param. There f16 has steps 8 times
        // as fine as bf16, and at most 6e-8 for a small param.
        let [bf16, f16] = [DType::BF16, DType::F16].map(|d| ty.with_dtype(d));
        // The param with its rest, and the state that holds the rest.
        let whole = match self.rest {
            true => {
                let s = state(self.g, &format!("{name}.rest"), &f16, Init::Zeros, Some(p))?;
                let origin = update_origin(&scope);
                let w = self.push(Op::Param(p), &[], None, origin.clone())?;
                let r = self.push(Op::State(s), &[], None, origin.clone())?;
                let mut e = Emit { g: self.g, origin };
                let r = e.typed(Op::Cast, &[r], &ty);
                Some((e.add(w, r), s))
            }
            false => None,
        };
        let mut vals: Vec<Option<NodeId>> = vec![None; t.nodes.len()];
        // A step built for this type is copied with its ops and its types.
        // An elementwise one is applied at the param's shape.
        let each = self.each;
        for (i, node) in t.nodes.iter().enumerate() {
            if self.uniform[i] {
                if !each {
                    vals[i] = Some(self.shared(i)?);
                }
                continue;
            }
            let origin = self.origin(i, &scope);
            let v = match node.op {
                Op::Param(_) => match whole {
                    Some((w, _)) => w,
                    None => self.push(Op::Param(p), &[], None, origin)?,
                },
                Op::Input(_) => d,
                Op::State(s) => self.push(Op::State(states[s as usize]), &[], None, origin)?,
                _ if !each => {
                    let args: Vec<NodeId> =
                        node.args.iter().map(|a| vals[a.index()].unwrap()).collect();
                    let declared = node.op.is_declared().then(|| node.ty.clone());
                    self.push(node.op.clone(), &args, declared, origin)?
                }
                Op::Unary(_) | Op::Binary(_) | Op::Where | Op::Cast => {
                    let args = node
                        .args
                        .iter()
                        .map(|a| self.value(a.index(), &mut vals, &ty, &scope))
                        .collect::<Result<Vec<_>, _>>()?;
                    let declared = (node.op == Op::Cast).then(|| at(&ty, &node.ty));
                    self.push(node.op.clone(), &args, declared, origin)?
                }
                _ => {
                    return Err(AdError::new(
                        None,
                        format!(
                            "the optimizer step uses `{}`, which is not elementwise",
                            node.op.name()
                        ),
                    ));
                }
            };
            vals[i] = Some(v);
        }
        for u in &t.updates {
            let v = self.value(u.value.index(), &mut vals, &ty, &scope)?;
            let target = match u.target {
                Persistent::Param(_) => Persistent::Param(p),
                Persistent::State(s) => Persistent::State(states[s as usize]),
            };
            let v = match self.last {
                Some(last) => {
                    let origin = self.origin(u.value.index(), &scope);
                    let old = match (target, whole) {
                        (Persistent::Param(_), Some((w, _))) => w,
                        (Persistent::Param(p), None) => {
                            self.push(Op::Param(p), &[], None, origin.clone())?
                        }
                        (Persistent::State(s), _) => {
                            self.push(Op::State(s), &[], None, origin.clone())?
                        }
                    };
                    let mut e = Emit { g: self.g, origin };
                    let last = e.broadcast(last, &e.ty(v).with_dtype(DType::Bool));
                    e.select(last, v, old)
                }
                None => v,
            };
            let (Persistent::Param(_), Some((_, s))) = (target, whole) else {
                self.g.add_update(target, v);
                continue;
            };
            let origin = self.origin(u.value.index(), &scope);
            let mut e = Emit { g: self.g, origin };
            let near = e.typed(Op::Cast, &[v], &bf16);
            let near = e.typed(Op::Cast, &[near], &ty);
            let rest = e.sub(v, near);
            let rest = e.typed(Op::Cast, &[rest], &f16);
            self.g.add_update(target, near);
            self.g.add_update(Persistent::State(s), rest);
        }
        Ok(())
    }
}
