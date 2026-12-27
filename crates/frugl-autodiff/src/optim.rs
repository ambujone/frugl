//! Optimizer assembly: from a forward graph to a training step graph.

use crate::emit::Emit;
use crate::{AdError, grad, split_params};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Leaf, NodeId, Op, Origin, ParamSource, Persistent, Phase,
    TensorType, UnaryOp,
};

/// The update applied to each parameter `p` with gradient `g`. The learning
/// rate is the runtime scalar `lr`. AdamW also reads the runtime scalar
/// `t`, the 1-based step number.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Optimizer {
    /// `p = p - lr * g`.
    Sgd,
    /// AdamW as in llm.c, with optimizer states `m.<param>` and `v.<param>`
    /// that start at zero:
    ///
    /// ```text
    /// m = beta1 * m + (1 - beta1) * g
    /// v = beta2 * v + (1 - beta2) * g * g
    /// m_hat = m / (1 - beta1^t)
    /// v_hat = v / (1 - beta2^t)
    /// p = p - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * p)
    /// ```
    AdamW {
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
    },
}

impl Optimizer {
    /// AdamW with llm.c's defaults: `beta1 = 0.9`, `beta2 = 0.999`,
    /// `eps = 1e-8` and no weight decay.
    pub fn adamw() -> Optimizer {
        Optimizer::AdamW {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

/// A training step graph and where its gradients are.
#[derive(Clone, Debug)]
pub struct Step {
    pub graph: Graph,
    /// `(param, gradient node)` for every parameter that gets an update.
    pub grads: Vec<(u32, NodeId)>,
}

/// Builds one training step from a forward graph whose output `loss` is a
/// scalar: param split, the gradient of the loss with respect to every
/// readable float parameter, and a built-in optimizer update for each
/// parameter that has a gradient. Parameters the loss does not depend on are
/// left unchanged. The scalars `lr` and `t` are declared if the graph does
/// not declare them already.
///
/// Programs that define their own optimizer use
/// [`build_template_step`](crate::build_template_step) instead.
pub fn build_step(fwd: &Graph, loss: &str, opt: Optimizer) -> Result<Step, AdError> {
    let Step { mut graph, grads } = differentiate(fwd, loss, &[])?;
    let mut e = Emit {
        g: &mut graph,
        origin: update_origin("update"),
    };
    let lr = scalar(&mut e, "lr")?;
    // Bias corrections 1 - beta^t, computed once for all parameters.
    let corrections = match opt {
        Optimizer::Sgd => None,
        Optimizer::AdamW { beta1, beta2, .. } => {
            let t = scalar(&mut e, "t")?;
            let mut correction = |beta: f64| {
                let s = TensorType::scalar(DType::F32);
                let b = e.konst(beta, &s);
                let bt = e.bin(BinaryOp::Pow, b, t);
                let one = e.konst(1.0, &s);
                e.sub(one, bt)
            };
            Some((correction(beta1), correction(beta2)))
        }
    };

    for &(p, d) in &grads {
        let (name, ty) = {
            let info = &e.g.params[p as usize];
            (info.name.clone(), info.ty.clone())
        };
        e.origin = update_origin(&format!("update/{name}"));
        let pv = e.op(Op::Param(p), &[]);
        let lr = splat(&mut e, lr, &ty);
        let step = match opt {
            Optimizer::Sgd => d,
            Optimizer::AdamW {
                beta1,
                beta2,
                eps,
                weight_decay,
            } => {
                let (bc1, bc2) = corrections.expect("computed for AdamW");
                let m = state(e.g, &format!("m.{name}"), &ty, Init::Zeros, Some(p))?;
                let v = state(e.g, &format!("v.{name}"), &ty, Init::Zeros, Some(p))?;
                let (mv, vv) = (e.op(Op::State(m), &[]), e.op(Op::State(v), &[]));
                let m2 = lerp(&mut e, beta1, mv, d);
                let d2 = e.mul(d, d);
                let v2 = lerp(&mut e, beta2, vv, d2);
                e.g.add_update(Persistent::State(m), m2);
                e.g.add_update(Persistent::State(v), v2);
                let bc1 = splat(&mut e, bc1, &ty);
                let bc2 = splat(&mut e, bc2, &ty);
                let mh = e.div(m2, bc1);
                let vh = e.div(v2, bc2);
                let sq = e.un(UnaryOp::Sqrt, vh);
                let eps = e.konst(eps, &ty);
                let den = e.add(sq, eps);
                let s = e.div(mh, den);
                if weight_decay == 0.0 {
                    s
                } else {
                    let wd = e.konst(weight_decay, &ty);
                    let decay = e.mul(wd, pv);
                    e.add(s, decay)
                }
            }
        };
        let delta = e.mul(lr, step);
        let new = e.sub(pv, delta);
        e.g.add_update(Persistent::Param(p), new);
    }
    Ok(Step { graph, grads })
}

/// Param split and the gradient of the scalar output `loss` with respect to
/// every readable float parameter but those named in `frozen`, without
/// updates. A param made from a slice of a frozen param is frozen too.
pub(crate) fn differentiate(fwd: &Graph, loss: &str, frozen: &[String]) -> Result<Step, AdError> {
    let mut g = split_params(fwd);
    let loss = g
        .output(loss)
        .ok_or_else(|| AdError::new(None, format!("no output named `{loss}`")))?;
    let params: Vec<u32> = (0..g.params.len() as u32)
        .filter(|&p| g.params[p as usize].ty.dtype.is_float() && !has_children(&g, p))
        .filter(|&p| !frozen.contains(&g.params[root(&g, p) as usize].name))
        .collect();
    for u in &g.updates {
        if let Persistent::Param(p) = u.target
            && params.contains(&p)
        {
            let name = &g.params[p as usize].name;
            return Err(AdError::new(
                None,
                format!("param `{name}` already has an update"),
            ));
        }
    }
    let wrt: Vec<Leaf> = params.iter().map(|&p| Leaf::Param(p)).collect();
    let grads = grad(&mut g, loss, &wrt)?;
    g.pass_stop_gradients();
    let grads: Vec<(u32, NodeId)> = params
        .iter()
        .zip(grads)
        .filter_map(|(&p, d)| Some((p, d?)))
        .collect();
    Ok(Step { graph: g, grads })
}

/// The root param that param `p` is a slice of, or `p` itself.
pub(crate) fn root(g: &Graph, p: u32) -> u32 {
    match g.params[p as usize].source {
        ParamSource::Slice { parent, .. } => parent,
        ParamSource::Init(_) => p,
    }
}

fn has_children(g: &Graph, p: u32) -> bool {
    g.params
        .iter()
        .any(|q| matches!(q.source, ParamSource::Slice { parent, .. } if parent == p))
}

pub(crate) fn update_origin(scope: &str) -> Origin {
    Origin {
        scope: scope.into(),
        phase: Phase::Update,
        ..Origin::default()
    }
}

/// Reads the runtime scalar `name`, declaring it if needed.
pub(crate) fn scalar(e: &mut Emit, name: &str) -> Result<NodeId, AdError> {
    let s = match e.g.lookup(name) {
        Some(Leaf::Scalar(s)) => s,
        Some(_) => {
            return Err(AdError::new(
                None,
                format!(
                    "the step reads a number `{name}`, so no param or input can have \
                     that name: rename it"
                ),
            ));
        }
        None => e.g.add_scalar(name),
    };
    Ok(e.op(Op::Scalar(s), &[]))
}

/// Declares a state of `ty`, an optimizer state of param `p` if given.
pub(crate) fn state(
    g: &mut Graph,
    name: &str,
    ty: &TensorType,
    init: Init,
    p: Option<u32>,
) -> Result<u32, AdError> {
    if g.lookup(name).is_some() {
        return Err(AdError::new(None, format!("`{name}` is already declared")));
    }
    Ok(g.add_state(name, ty.clone(), init, p))
}

/// An f32 scalar node converted to the dtype of `ty` and broadcast to it.
pub(crate) fn splat(e: &mut Emit, s: NodeId, ty: &TensorType) -> NodeId {
    let s = if ty.dtype == DType::F32 {
        s
    } else {
        e.typed(Op::Cast, &[s], &TensorType::scalar(ty.dtype))
    };
    e.broadcast(s, ty)
}

/// `beta * a + (1 - beta) * b`.
fn lerp(e: &mut Emit, beta: f64, a: NodeId, b: NodeId) -> NodeId {
    let ty = e.ty(a);
    let k = e.konst(beta, &ty);
    let k1 = e.konst(1.0 - beta, &ty);
    let x = e.mul(k, a);
    let y = e.mul(k1, b);
    e.add(x, y)
}
