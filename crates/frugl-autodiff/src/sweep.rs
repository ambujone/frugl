//! The gradient sweep.

use crate::AdError;
use crate::emit::Emit;
use crate::rules::{differentiable, vjp as rule};
use frugl_ir::{Graph, Leaf, Node, NodeId, Op, Origin, Phase};

/// Appends the gradient of the scalar `loss` with respect to each leaf in
/// `wrt` and returns the gradient nodes in the order of `wrt`. A leaf the
/// loss does not depend on gets `None` and no node is added for it.
pub fn grad(g: &mut Graph, loss: NodeId, wrt: &[Leaf]) -> Result<Vec<Option<NodeId>>, AdError> {
    check_node(g, loss)?;
    if g.ty(loss).rank() != 0 {
        return Err(AdError::new(
            Some(loss),
            format!("the loss must be a scalar, got {}", g.ty(loss)),
        ));
    }
    sweep(g, &[(loss, None)], wrt)
}

/// Appends the vector-Jacobian product of node `output` with the cotangent
/// `seed`: the gradient of `sum(seed * output)` with respect to each leaf in
/// `wrt`. `seed` must have the type of `output`. Returns the gradient nodes
/// in the order of `wrt`, with `None` for leaves `output` does not depend on.
pub fn vjp(
    g: &mut Graph,
    output: NodeId,
    seed: NodeId,
    wrt: &[Leaf],
) -> Result<Vec<Option<NodeId>>, AdError> {
    check_node(g, output)?;
    check_node(g, seed)?;
    if g.ty(seed) != g.ty(output) {
        return Err(AdError::new(
            Some(seed),
            format!("seed is {} but the output is {}", g.ty(seed), g.ty(output)),
        ));
    }
    sweep(g, &[(output, Some(seed))], wrt)
}

/// Appends the product of the Hessian of the scalar `loss` with a vector,
/// whose part for the leaf `wrt[k]` is the node `v[k]`: the gradient of
/// `sum(grad(loss) * v)` with `v` held constant. It builds no Hessian and
/// takes about as much work as a few gradients. Returns one node for each
/// leaf, with `None` where the product is 0 for every `v`.
pub fn hvp(
    g: &mut Graph,
    loss: NodeId,
    wrt: &[Leaf],
    v: &[NodeId],
) -> Result<Vec<Option<NodeId>>, AdError> {
    if v.len() != wrt.len() {
        let message = format!("{} vectors for {} leaves", v.len(), wrt.len());
        return Err(AdError::new(None, message));
    }
    for (&w, &v) in wrt.iter().zip(v) {
        check_node(g, v)?;
        if let Some(t) = g.leaf_type(w)
            && t != *g.ty(v)
        {
            let name = g.leaf_name(w).unwrap_or("?");
            let message = format!("the vector is {} but `{name}` is {t}", g.ty(v));
            return Err(AdError::new(Some(v), message));
        }
    }
    let grads = grad(g, loss, wrt)?;
    // One sweep for all gradients, as they share most of their nodes.
    let seeds = grads
        .iter()
        .zip(v)
        .filter_map(|(d, &v)| Some(((*d)?, Some(v))));
    sweep(g, &seeds.collect::<Vec<_>>(), wrt)
}

fn check_node(g: &Graph, id: NodeId) -> Result<(), AdError> {
    if id.index() < g.nodes.len() {
        Ok(())
    } else {
        Err(AdError::new(None, format!("node {id} does not exist")))
    }
}

/// Walks the nodes up to the last of `outputs`, each given with its seed, in
/// reverse order. A node gets a gradient only if it is on a path from a `wrt`
/// leaf to an output: it must depend on a `wrt` leaf through float values in
/// differentiable argument positions ("active") and its gradient must be
/// reached from an output. Gradients from several consumers are summed. A
/// seed of `None` means a constant 1, created only if the output is active.
fn sweep(
    g: &mut Graph,
    outputs: &[(NodeId, Option<NodeId>)],
    wrt: &[Leaf],
) -> Result<Vec<Option<NodeId>>, AdError> {
    for &(output, _) in outputs {
        if !g.ty(output).dtype.is_float() {
            return Err(AdError::new(
                Some(output),
                format!("cannot differentiate a {} value", g.ty(output)),
            ));
        }
    }
    for &w in wrt {
        match g.leaf_type(w) {
            Some(t) if t.dtype.is_float() => {}
            Some(t) => {
                return Err(AdError::new(
                    None,
                    format!(
                        "`{}` is {t} and has no gradient",
                        g.leaf_name(w).unwrap_or("?")
                    ),
                ));
            }
            None => return Err(AdError::new(None, format!("{w:?} does not exist"))),
        }
    }

    let end = outputs.iter().map(|(o, _)| o.index() + 1).max();
    let end = end.unwrap_or(0);
    let mut active = vec![false; end];
    for i in 0..end {
        let n = &g.nodes[i];
        active[i] = n.ty.dtype.is_float()
            && match n.op.leaf() {
                Some(l) => wrt.contains(&l),
                None => n
                    .args
                    .iter()
                    .enumerate()
                    .any(|(k, a)| active[a.index()] && differentiable(&n.op, k)),
            };
    }

    let mut out = vec![None; wrt.len()];
    let mut grads: Vec<Option<NodeId>> = vec![None; end];
    for &(output, seed) in outputs {
        if !active[output.index()] {
            continue;
        }
        let origin = backward_origin(g.node(output));
        let seed = seed.unwrap_or_else(|| {
            let (ty, origin) = (g.ty(output).clone(), origin.clone());
            Emit { g, origin }.konst(1.0, &ty)
        });
        // Two gradients can be the same node, as those of `a + b` are.
        let sum = accumulate(g, origin, grads[output.index()], seed);
        grads[output.index()] = Some(sum);
    }
    for i in (0..end).rev() {
        let Some(dy) = grads[i] else { continue };
        let n = g.nodes[i].clone();
        let origin = backward_origin(&n);
        if let Some(l) = n.op.leaf() {
            let k = wrt.iter().position(|&w| w == l).unwrap();
            out[k] = Some(accumulate(g, origin, out[k], dy));
            continue;
        }
        let want: Vec<bool> = n
            .args
            .iter()
            .enumerate()
            .map(|(k, a)| active[a.index()] && differentiable(&n.op, k))
            .collect();
        // A gather's table gradient is a scatter_add. If the table already
        // has a gradient, as a tied embedding has from the LM head, the
        // scatter_add adds to it instead of making a second table.
        if let Op::Gather { axis } = n.op
            && want[0]
            && let Some(acc) = grads[n.args[0].index()]
        {
            let ty = g.ty(acc).clone();
            let op = Op::ScatterAdd { axis, acc: true };
            let d = Emit { g, origin }.typed(op, &[dy, n.args[1], acc], &ty);
            grads[n.args[0].index()] = Some(d);
            continue;
        }
        let mut e = Emit { g, origin };
        let contrib = rule(&mut e, &n, NodeId(i as u32), dy, &want).map_err(|m| AdError {
            node: Some(NodeId(i as u32)),
            message: m,
        })?;
        for (a, c) in n.args.iter().zip(contrib) {
            if let Some(c) = c {
                let origin = backward_origin(g.node(*a));
                grads[a.index()] = Some(accumulate(g, origin, grads[a.index()], c));
            }
        }
    }
    Ok(out)
}

fn accumulate(g: &mut Graph, origin: Origin, acc: Option<NodeId>, d: NodeId) -> NodeId {
    match acc {
        None => d,
        Some(p) => Emit { g, origin }.add(p, d),
    }
}

/// The origin of nodes generated for the gradient of `n`: its span and
/// layer, phase `Backward`, and its scope with the leading `fwd` replaced by
/// `bwd` (or `bwd/` prepended).
fn backward_origin(n: &Node) -> Origin {
    let s = &n.origin.scope;
    let scope = match s.strip_prefix("fwd") {
        Some(rest) if rest.is_empty() || rest.starts_with('/') => format!("bwd{rest}"),
        _ if s.is_empty() => format!("bwd/{}", n.op.name()),
        _ => format!("bwd/{s}"),
    };
    Origin {
        scope,
        phase: Phase::Backward,
        ..n.origin.clone()
    }
}
