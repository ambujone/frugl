//! Central-difference gradient checks in f64.
//!
//! The scalar being differentiated is `L = sum(cotangent * output)` for one
//! graph output, so any output shape can be checked against a vector-Jacobian
//! product. For a rank-0 loss, use a cotangent of 1.

use crate::{Env, EvalError, Tensor, eval_nodes};
use frugl_ir::{Graph, Leaf, NodeId};

#[derive(Clone, Copy, Debug)]
pub struct Tolerance {
    /// Central-difference step.
    pub eps: f64,
    pub rtol: f64,
    pub atol: f64,
}

impl Default for Tolerance {
    /// `eps = 1e-6` and `rtol = 1e-6` as in the design's test plan, with an
    /// absolute floor of 1e-8 for entries whose gradient is near zero.
    fn default() -> Self {
        Tolerance {
            eps: 1e-6,
            rtol: 1e-6,
            atol: 1e-8,
        }
    }
}

/// Result of comparing analytic and numeric gradients.
#[derive(Clone, Debug)]
pub struct GradCheck {
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    /// Flat index of the entry with the largest `|a - n| - rtol * max(|a|, |n|)`.
    pub worst: usize,
    pub analytic: Vec<f64>,
    pub numeric: Vec<f64>,
    pub passed: bool,
}

fn weighted(g: &Graph, env: &Env<f64>, out: NodeId, cot: &Tensor<f64>) -> Result<f64, EvalError> {
    let vals = eval_nodes(g, env)?;
    let v = &vals[out.index()];
    Ok(v.data.iter().zip(&cot.data).map(|(a, b)| a * b).sum())
}

/// Numeric derivative of `sum(cotangent * output)` with respect to each
/// listed flat element of `wrt` (every element when `coords` is `None`).
pub fn numeric_vjp(
    g: &Graph,
    env: &Env<f64>,
    output: NodeId,
    cotangent: &Tensor<f64>,
    wrt: Leaf,
    coords: Option<&[usize]>,
    eps: f64,
) -> Result<Vec<f64>, EvalError> {
    let name = g.leaf_name(wrt).unwrap_or("?").to_string();
    if cotangent.shape != g.ty(output).shape {
        return Err(EvalError(format!(
            "cotangent shape {:?} does not match output {}",
            cotangent.shape,
            g.ty(output)
        )));
    }
    let base = env.get(g, wrt)?;
    let all: Vec<usize> = (0..base.data.len()).collect();
    let coords = coords.unwrap_or(&all);
    let mut env = env.clone();
    let mut grad = Vec::with_capacity(coords.len());
    for &c in coords {
        let mut probe = |delta: f64| {
            let mut t = base.clone();
            t.data[c] += delta;
            env.set(g, &name, t)?;
            weighted(g, &env, output, cotangent)
        };
        let (hi, lo) = (probe(eps)?, probe(-eps)?);
        grad.push((hi - lo) / (2.0 * eps));
    }
    Ok(grad)
}

/// Compares `analytic` (the gradient of `sum(cotangent * output)` with respect
/// to `wrt`, at `coords` or at every element) against central differences.
#[allow(clippy::too_many_arguments)]
pub fn check(
    g: &Graph,
    env: &Env<f64>,
    output: NodeId,
    cotangent: &Tensor<f64>,
    wrt: Leaf,
    analytic: &[f64],
    coords: Option<&[usize]>,
    tol: Tolerance,
) -> Result<GradCheck, EvalError> {
    let numeric = numeric_vjp(g, env, output, cotangent, wrt, coords, tol.eps)?;
    if numeric.len() != analytic.len() {
        return Err(EvalError(format!(
            "{} analytic values for {} coordinates",
            analytic.len(),
            numeric.len()
        )));
    }
    let (mut max_abs_err, mut max_rel_err, mut worst, mut worst_excess, mut passed) =
        (0.0f64, 0.0f64, 0, f64::NEG_INFINITY, true);
    for (i, (&a, &n)) in analytic.iter().zip(&numeric).enumerate() {
        let err = (a - n).abs();
        let scale = a.abs().max(n.abs());
        max_abs_err = max_abs_err.max(err);
        if scale > 0.0 {
            max_rel_err = max_rel_err.max(err / scale);
        }
        let excess = err - tol.rtol * scale;
        if excess > worst_excess {
            (worst, worst_excess) = (i, excess);
        }
        passed &= err <= tol.atol + tol.rtol * scale;
    }
    Ok(GradCheck {
        max_abs_err,
        max_rel_err,
        worst,
        analytic: analytic.to_vec(),
        numeric,
        passed,
    })
}
